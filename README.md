CUDA Q/K RoPE：四组消融实验

本项目实现 FP32 Rotary Position Embedding（RoPE）CUDA kernel，并在 GQA 场景下对 Q/K RoPE 的两类优化进行四组消融：

Q/K launch fusion：将 Q、K 的两次 RoPE kernel launch 合并为一次；
float2 pair-level 访问：每个线程以一个 float2 读写一个相邻 RoPE pair。

张量布局：

[B, S, H, D]

RoPE 使用 interleaved pairing：

(x[0], x[1]), (x[2], x[3]), ...

每个 pair 的旋转计算为：

y0 = x0 * cos - x1 * sin
y1 = x0 * sin + x1 * cos
1. 四组消融设计
实现	Q/K Launch 数	Pair 访存形式
Separate Scalar	2	标量 float
Separate float2	2	float2
Fused Scalar	1	标量 float
Fused float2	1	float2

这四组对比能够分离两类优化的贡献：

Separate Scalar / Separate float2
= float2 本身的影响

Separate Scalar / Fused Scalar
= Q/K launch fusion 本身的影响

Separate float2 / Fused float2
= float2 条件下 launch fusion 的影响

Fused Scalar / Fused float2
= launch fusion 后 float2 的额外影响
2. 实现说明
Separate Scalar

Q、K 分别启动一个标量 RoPE kernel：

Q scalar kernel
K scalar kernel

每个线程处理一个 (x0, x1) pair。

Separate float2

Q、K 分别启动一个 float2 RoPE kernel：

Q float2 kernel
K float2 kernel

一个 float2 对应一个 RoPE pair：

value.x -> x0
value.y -> x1

该路径保留两次 launch，仅改变 pair 级读写形式。

Fused Scalar

将 Q、K 的所有 pair 拼接为统一工作空间：

[Q pairs][K pairs]

一个 kernel launch 内，线程根据全局 work id 判断自己处理 Q 还是 K。

Fused float2

在 Fused Scalar 基础上，以 float2 读写 Q/K pair：

one fused launch
+ float2 pair-level access
3. 正确性验证

覆盖以下场景：

CPU 手工 RoPE 旋转样例；
GQA-like shape：QH 与 KVH 不同；
rotary_dim < D 时非旋转尾部复制；
Separate Scalar、Separate float2、Fused Scalar、Fused float2 与 CPU Reference 对齐；
Scalar 与 float2 路径逐元素对齐；
Separate 与 Fused 路径逐元素对齐。

测试中四条 GPU 路径均与 CPU Reference 对齐，最大绝对误差处于 FP32 浮点舍入误差范围。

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

所有结果取连续 5 次 benchmark 的中位数。

不计入计时：

RoPE cache 构建
cudaMalloc / cudaFree
H2D / D2H

计时方式：

CUDA Event
衡量 GPU stream 内的 kernel 执行时间。
Host Sync
使用 host wall-clock；
每次 launch 后调用 cudaDeviceSynchronize()；
包含 CPU launch、驱动提交、GPU 执行与同步等待；
仅用于 Decode 串行延迟评估。
6. Benchmark 结果
6.1 Decode
B=1, S=1, QH=32, KVH=8, D=128
CUDA Event
方法	延迟
Separate Scalar	4.846 us
Separate float2	4.573 us
Fused Scalar	2.437 us
Fused float2	2.288 us
Host Sync
方法	延迟
Separate Scalar	9.948 us
Separate float2	9.865 us
Fused Scalar	7.636 us
Fused float2	7.548 us

关键对比：

对比	CUDA Event	Host Sync
Scalar → Separate float2	1.060x	1.008x
Separate Scalar → Fused Scalar	1.989x	1.303x
Separate float2 → Fused float2	1.999x	1.307x
Fused Scalar → Fused float2	1.065x	1.012x
Separate Scalar → Fused float2	2.118x	1.318x
6.2 Prefill
场景	Separate Scalar	Separate float2	Fused Scalar	Fused float2
S=128	8.065 us	7.544 us	6.412 us	5.568 us
S=512	41.671 us	41.732 us	40.587 us	40.861 us
S=2048	155.337 us	155.374 us	152.735 us	153.119 us
Prefill S=128
对比	加速比
Scalar → Separate float2	1.069x
Separate Scalar → Fused Scalar	1.258x
Separate float2 → Fused float2	1.355x
Fused Scalar → Fused float2	1.152x
Separate Scalar → Fused float2	1.449x
Prefill S=512
对比	加速比
Separate Scalar → Fused Scalar	1.027x
Separate float2 → Fused float2	1.021x
Separate Scalar → Fused float2	1.020x
Prefill S=2048
对比	加速比
Separate Scalar → Fused Scalar	1.017x
Separate float2 → Fused float2	1.015x
Separate Scalar → Fused float2	1.014x
7. 实验结论
Q/K launch fusion 是 Decode 的主要优化来源

Decode 场景下：

CUDA Event:
Separate Scalar -> Fused Scalar
4.846 us -> 2.437 us
1.989x

Host Sync:
Separate Scalar -> Fused Scalar
9.948 us -> 7.636 us
1.303x

将 Q/K 从两次 launch 合并为一次后，端到端串行 Decode 延迟稳定下降约 23%。

float2 对 Decode 端到端收益有限

Decode Host Sync 中：

Separate Scalar -> Separate float2:
9.948 us -> 9.865 us

Fused Scalar -> Fused float2:
7.636 us -> 7.548 us

float2 的端到端影响约为 1%，远小于 launch fusion。Decode 的主要瓶颈是 kernel launch、驱动提交和同步等待，而非 pair 级访存。

S=128 时 float2 和 fusion 都有贡献

短 Prefill 下：

Separate Scalar -> Fused float2:
8.065 us -> 5.568 us
1.449x

此时 fusion 提供主要收益，float2 还能带来约 7%~15% 的额外改善。

长 Prefill 以数据读写为主

S=512 与 S=2048 时：

Fused Scalar 与 Fused float2 基本持平
Separate 与 Fused 的差距也收敛到约 1%~3%

说明长序列 RoPE 的主要瓶颈是 Q/K 输入读取和输出写回的 global memory 流量；减少一次 kernel launch 无法显著减少总访存量。

8. 后续方向

FP32 standalone RoPE 的 launch fusion 已完成验证。后续更有价值的方向：

BF16 / FP16 RoPE
使用 __nv_bfloat162 或 half2，降低 Q/K 读写字节数。
QKV GEMM Epilogue 融合
在 Q/K 投影结果仍位于寄存器时直接执行 RoPE；
避免 standalone RoPE 再次读取未旋转 Q/K；
这是更接近生产推理引擎的优化方向。
9. 文件结构
.
├── main.cu          # 四组正确性验证、CUDA Event 与 Host Sync benchmark
├── rope_kernel.cu   # Scalar、float2、Q/K Fused Scalar、Q/K Fused float2
└── README.md