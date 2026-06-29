CUDA Q/K RoPE：Launch Fusion 与 float2 优化

本项目实现并评测 FP32 Rotary Position Embedding（RoPE）CUDA kernel，重点验证 Q/K 独立 RoPE 的 launch fusion，以及 float2 向量化访问在 Decode 与 Prefill 场景中的效果。

张量布局：

[B, S, H, D]

RoPE 采用 interleaved pair 形式：

(x[0], x[1]), (x[2], x[3]), ...

每个 pair 的旋转计算为：

y0 = x0 * cos - x1 * sin
y1 = x0 * sin + x1 * cos
1. 优化背景

在 GQA 场景中，Q 和 K 的 head 数通常不同，例如：

QH = 32
KVH = 8
D = 128

传统实现会分别对 Q、K 启动一次 RoPE kernel：

Q RoPE kernel launch
K RoPE kernel launch

这在 Decode 阶段尤其不划算：S=1 时计算量很小，kernel launch 和同步开销占比较高。

本项目将 Q/K RoPE 合并为一次 kernel launch，并进一步实现 float2 版本。

2. 实现版本
2.1 Separate Scalar Q+K

Q 和 K 分别启动 Scalar RoPE kernel：

Q scalar kernel
K scalar kernel

总共两次 CUDA launch，是性能 baseline。

2.2 Fused Scalar Q+K

一个 kernel 覆盖 Q 与 K 的所有 RoPE pair：

一个 fused kernel
├── 前半部分工作项处理 Q
└── 后半部分工作项处理 K

每个线程只处理 Q 或 K 中的一个相邻 float pair。

该版本只改变 launch 数量：

2 launches -> 1 launch
2.3 Fused float2 Q+K

在 Fused Scalar 基础上，将相邻两个 float reinterpret 为一个 float2：

float2 value = q2[local_pair_id]
// 或
float2 value = k2[local_pair_id]

一个线程通过一次 float2 load 和一次 float2 store 处理一个 RoPE pair：

value.x -> x0
value.y -> x1

该版本同时具备：

Q/K launch fusion
+ float2 pair-level vectorized access
3. 功能与正确性验证

项目覆盖以下测试：

CPU 手工 RoPE 旋转样例
Q/K GQA-like shape：QH 与 KVH 不同
rotary_dim < D 时非旋转尾部复制
Separate Scalar、Fused Scalar、Fused float2 与 CPU Reference 对齐
Fused Scalar 与 Separate Scalar 逐元素对齐
Fused float2 与 Fused Scalar 逐元素对齐

测试中，各 GPU 路径均与 CPU Reference 对齐，最大绝对误差处于 FP32 浮点舍入误差范围内。

4. 构建与运行

编译：

nvcc -O3 -std=c++17 -arch=sm_86 \
  main.cu rope_kernel.cu -o rope_test

正确性测试：

./rope_test

运行 benchmark：

./rope_test --bench
5. Benchmark 设置

测试环境：

GPU: NVIDIA A40
编译参数: -O3 -std=c++17 -arch=sm_86
数据类型: FP32
布局: [B, S, H, D]
QH = 32
KVH = 8
D = 128
rotary_dim = 128

计时不包含：

RoPE cache 构建
cudaMalloc / cudaFree
H2D / D2H

计时方式包括：

CUDA Event
测量 GPU stream 内 kernel 执行时间。
不直接反映 CPU 发射和同步等待开销。
Host Sync
使用 host wall-clock。
每轮调用后执行 cudaDeviceSynchronize()。
包含 CPU launch、驱动提交、GPU 执行和同步等待。
用于模拟 Decode 单步串行等待延迟。
6. Benchmark 结果
6.1 Decode

Shape：

B=1, S=1, QH=32, KVH=8, D=128
CUDA Event
方法	延迟
Separate Scalar Q+K	5.838 us
Fused Scalar Q+K	2.975 us
Fused float2 Q+K	2.944 us
对比	加速比
Separate Scalar / Fused Scalar	1.962x
Separate Scalar / Fused float2	1.983x
Fused Scalar / Fused float2	1.011x
Host Sync
方法	延迟
Separate Scalar Q+K	10.394 us
Fused Scalar Q+K	8.033 us
Fused float2 Q+K	7.977 us
对比	加速比
Separate Scalar / Fused Scalar	1.294x
Separate Scalar / Fused float2	1.303x
Fused Scalar / Fused float2	1.007x

Fused float2 相比 Separate Scalar：

Host Sync 延迟：
10.394 us -> 7.977 us

降低约 23.3%
6.2 Prefill
Prefill S=128
方法	延迟
Separate Scalar Q+K	8.135 us
Fused Scalar Q+K	6.389 us
Fused float2 Q+K	5.586 us
对比	加速比
Separate Scalar / Fused Scalar	1.273x
Separate Scalar / Fused float2	1.456x
Fused Scalar / Fused float2	1.144x
Prefill S=512
方法	延迟
Separate Scalar Q+K	41.697 us
Fused Scalar Q+K	40.591 us
Fused float2 Q+K	40.875 us
对比	加速比
Separate Scalar / Fused Scalar	1.027x
Separate Scalar / Fused float2	1.020x
Fused Scalar / Fused float2	0.993x
Prefill S=2048
方法	延迟
Separate Scalar Q+K	155.416 us
Fused Scalar Q+K	152.750 us
Fused float2 Q+K	153.114 us
对比	加速比
Separate Scalar / Fused Scalar	1.017x
Separate Scalar / Fused float2	1.015x
Fused Scalar / Fused float2	0.998x
7. 实验结论
Decode 的主要收益来自 Q/K Launch Fusion

在 B=1, S=1 的 Decode 场景：

CUDA Event：
5.838 us -> 2.944 us
约 1.983x

Host Sync：
10.394 us -> 7.977 us
约 1.303x

说明 Q/K fusion 不仅减少了 GPU stream 内的 kernel 时间，也降低了端到端串行同步延迟。

float2 在 Decode 中收益较小

Decode 下：

Fused Scalar: 2.975 us
Fused float2: 2.944 us

float2 只带来约 1% 的额外优化。该场景的核心瓶颈是小 kernel 的 launch 和调度开销，而不是 pair 级访存。

长 Prefill 接近带宽瓶颈

当 S=512 和 S=2048 时：

Fused Scalar 与 Fused float2 基本持平
Separate 与 Fused 的差距也缩小到约 1%~3%

说明长序列 Prefill 中，Q/K 数据读写成为主导，减少一次 kernel launch 无法显著改变总显存流量。

8. 后续工作

当前 benchmark 还缺少一组：

Separate float2 Q+K

补齐后可形成严格四组消融：

版本	Q/K Launch 数	数据访问
Separate Scalar	2	Scalar
Separate float2	2	float2
Fused Scalar	1	Scalar
Fused float2	1	float2

这样可分别量化：

单纯 float2 的收益；
单纯 Q/K fusion 的收益；
float2 与 fusion 叠加后的收益。

更长期的优化方向是将 RoPE 融合进 QKV GEMM epilogue，在 Q/K 结果仍位于寄存器时直接旋转，消除 standalone RoPE 对未旋转 Q/K 的额外 global read。

9. 文件结构
.
├── main.cu          # 正确性验证、CUDA Event 与 Host Sync benchmark
├── rope_kernel.cu   # Scalar、Q/K Fused Scalar、Q/K Fused float2 kernel
└── README.md