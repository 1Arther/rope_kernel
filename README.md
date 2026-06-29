# CUDA RoPE Kernel：float2 向量化与 Token-Tiled Cache 复用实验

本项目实现并评测 FP32 RoPE（Rotary Position Embedding）CUDA kernel，布局为 `[B, S, H, D]`，采用 interleaved pair 形式：

```text
(x[0], x[1]), (x[2], x[3]), ...

RoPE 对每个 pair 执行：

y0 = x0 * cos - x1 * sin
y1 = x0 * sin + x1 * cos

项目重点比较三类实现：

Scalar Naive：一个线程处理一个 (x0, x1) pair，使用标量 float 读写。
float2 Vectorized：一个线程处理一个 float2 pair，使用 8B 向量化读写。
Token-Tiled float2：一个 block 固定处理同一个 token 的多个 head，将该 token 的 cos/sin 缓存到 shared memory，供多个 head 复用。
1. 功能特性
支持张量布局 [B, S, H, D]
支持 interleaved RoPE
支持 rotary_dim <= D
支持非旋转尾部维度直接复制
支持 position offset 构建 RoPE cache
支持 GQA/MQA 场景下 Q/K 不同 head 数
提供 CPU Reference、CUDA Scalar、CUDA float2、CUDA Token-Tiled 四条对照路径
支持 Decode、Prefill S=128/512/2048 benchmark
支持 ROPE_TOKEN_HEADS_PER_BLOCK=4/8/16 编译时 tile 参数调优
2. RoPE Cache 布局

cos_cache 与 sin_cache 的逻辑布局：

[S, rotary_dim / 2]

对于 token s、pair p：

cos_value = cos_cache[s][p]
sin_value = sin_cache[s][p]

RoPE cache 与 batch b、head h 无关；同一个 token 的所有 head 共享相同的 cos/sin。

3. Kernel 设计
3.1 Scalar Naive

一个线程处理一个相邻 float pair：

thread -> (b, s, h, pair)

核心流程：

读取 x0, x1
读取 cos[s][pair], sin[s][pair]
执行二维旋转
写回 y0, y1

该版本用于建立正确性与性能 baseline。

3.2 float2 Vectorized

将连续的两个 float reinterpret 为一个 float2：

float2 value = x2[flat_pair_id]

value.x == x[2 * flat_pair_id]
value.y == x[2 * flat_pair_id + 1]

因此每个线程通过一次 8B load 与一次 8B store 完成一个 pair 的读写：

Scalar：
2 次 float load + 2 次 float store

float2：
1 次 float2 load + 1 次 float2 store

float2 路径避免了 Scalar 路径中 (x0, x1) 两条标量访存形成的 stride 访问模式。

3.3 Token-Tiled float2 + Shared Memory

当前专门针对：

D = 128
pairs_per_head = 64

设计。

一个 token 的多个 head 被分成若干组，每个 block 负责：

一个 token × 若干个 head × 64 个 pair

例如 heads_per_block = 4：

blockDim.x = 4 × 64 = 256

thread 0~63      -> head 0, pair 0~63
thread 64~127    -> head 1, pair 0~63
thread 128~191   -> head 2, pair 0~63
thread 192~255   -> head 3, pair 0~63

前 64 个线程负责将当前 token 的：

cos[0..63]
sin[0..63]

从 global memory 读入 shared memory：

global cos/sin
      ↓
shared_cos/shared_sin
      ↓
同一 block 内多个 head 复用

Token-tiled 的原始假设是：同一 token 的不同 head 使用相同 RoPE cache，显式 shared-memory 复用可能减少 cache/global 路径访问。

4. 构建

默认使用 4 heads/block：

nvcc -O3 -std=c++17 -arch=sm_86 \
  main.cu rope_kernel.cu -o rope_test

分别构建 4、8、16 heads/block 版本：

nvcc -O3 -std=c++17 -arch=sm_86 \
  -DROPE_TOKEN_HEADS_PER_BLOCK=4 \
  main.cu rope_kernel.cu -o rope_test_h4

nvcc -O3 -std=c++17 -arch=sm_86 \
  -DROPE_TOKEN_HEADS_PER_BLOCK=8 \
  main.cu rope_kernel.cu -o rope_test_h8

nvcc -O3 -std=c++17 -arch=sm_86 \
  -DROPE_TOKEN_HEADS_PER_BLOCK=16 \
  main.cu rope_kernel.cu -o rope_test_h16

约束：

heads_per_block × (D / 2) <= 1024

对于 D=128：

heads/block	threads/block
4	256
8	512
16	1024
5. 运行

仅运行正确性测试：

./rope_test_h4

运行 benchmark：

./rope_test_h4 --bench

批量比较 tile 大小：

for hp in 4 8 16; do
  echo "========== ${hp} heads/block =========="
  ./rope_test_h${hp} --bench | awk '
    /^---- / ||
    /^CUDA float2:/ ||
    /^CUDA token-tiled float2:/ ||
    /^float2 \/ token-tiled speedup:/
  '
done
6. 正确性验证

已覆盖：

CPU 手工旋转样例
CPU in-place RoPE
Position offset cache
GQA-like Q/K 不同 head 数
rotary_dim < D 的非旋转尾部复制
Prefill S=2048
Scalar、float2、Token-Tiled 与 CPU Reference 对齐
Token-Tiled 与 float2 逐元素对齐

在 A40 上，最大误差量级约为：

1e-7 ~ 1e-6

Token-Tiled 与 float2 的输出逐元素一致：

max_abs_error = 0
7. Nsight Compute 分析

测试形状：

B=1, S=2048, H=32, D=128, rotary_dim=128

Scalar Naive profile：

指标	数值
Kernel Duration	121.63 us
DRAM Throughput	88.63%
Memory Throughput	616.11 GB/s
Compute Throughput	40.92%
Achieved Occupancy	88.09%
Registers / Thread	24

float2 profile：

指标	数值
Kernel Duration	121.34 us
DRAM Throughput	88.47%
Memory Throughput	614.77 GB/s
Compute Throughput	34.64%
Achieved Occupancy	88.42%
Registers / Thread	22

分析结论：

长 Prefill 时 kernel 接近 DRAM 吞吐上限，属于 memory-bound。
float2 将寄存器数从 24 降到 22，但没有显著改变整体带宽瓶颈。
Scalar 路径存在未合并 global access 提示；float2 改善 pair 级读写访问形式。
主要数据流量来自输入 x 读取与输出 out 写回，而不是仅来自 cos/sin cache。
L1TEX scoreboard stall 占比较高，说明线程经常等待 memory subsystem 返回数据。
8. A40 Benchmark 结果

测试环境：

GPU: NVIDIA A40
CUDA 编译参数：-O3 -std=c++17 -arch=sm_86
数据类型：FP32
Shape：B=1, H=32, D=128, rotary_dim=128
计时方式：CUDA Event
不计入：RoPE cache 构建、cudaMalloc/cudaFree、H2D/D2H
8.1 float2 与 Token-Tiled 对比
4 heads/block
场景	float2	Token-Tiled	float2 / tiled
Decode	2.945 us	3.275 us	0.899x
Prefill S=128	4.712 us	4.520 us	1.043x
Prefill S=512	32.767 us	32.934 us	0.995x
Prefill S=2048	121.532 us	121.347 us	1.002x
8 heads/block
场景	float2	Token-Tiled	float2 / tiled
Decode	2.676 us	2.703 us	0.990x
Prefill S=128	4.719 us	4.981 us	0.947x
Prefill S=512	32.742 us	32.933 us	0.994x
Prefill S=2048	121.486 us	120.819 us	1.006x
16 heads/block
场景	float2	Token-Tiled	float2 / tiled
Decode	2.711 us	2.813 us	0.964x
Prefill S=128	4.706 us	6.946 us	0.677x
Prefill S=512	32.707 us	34.060 us	0.960x
Prefill S=2048	121.494 us	125.708 us	0.966x
9. 实验结论
9.1 Token-Tiled 未获得稳定长 Prefill 加速

S=512 与 S=2048 下，4/8 heads-block 与 float2 基线基本持平；8 heads/block 在 S=2048 的 1.006x 差异不足以视为稳定收益。

原因：

D=128 时，一份 cos/sin cache 只有：

64 pair × 2 arrays × 4B = 512B

float2 baseline 的 256-thread block 本身已经自然覆盖：

同一个 token 的 4 个 head
小型 cos/sin 工作集很可能已被 L1/L2 cache 自动复用。

显式 shared-memory 缓存增加了：

global -> shared 数据搬运
__syncthreads() 同步
shared memory 读写
更复杂的 block 映射
这些额外开销抵消了显式复用带来的收益。
9.2 16 heads/block 明显不合适

16 heads/block 对应：

1024 threads/block

在 A40 上会降低单个 SM 可并发驻留的 block 数与 warp 调度弹性，削弱隐藏访存延迟的能力，因此在各 Prefill shape 下均变慢。

9.3 后续优化方向

Standalone RoPE 已经接近 DRAM 带宽瓶颈，继续增加 shared-memory tile 很难带来稳定收益。

更有价值的方向：

Q/K fused + float2
将 Q 与 K 的 RoPE 从两次 launch 合并为一次 launch。
主要面向 Decode，减少 kernel launch 与同步开销。
融合到 QKV Projection Epilogue
在 QKV GEMM 输出仍位于寄存器时直接执行 RoPE。
消除 standalone RoPE 对未旋转 Q/K 的一次额外 global read。
这是减少大头显存流量的生产级优化方向。
BF16 / FP16 RoPE
使用 __nv_bfloat162 或 half2 降低读写字节数。
更接近大模型实际推理精度路径。
10. 项目结构
.
├── main.cu            # 正确性测试、CPU reference benchmark、CUDA benchmark
├── rope_kernel.cu     # Scalar / float2 / Token-Tiled CUDA kernel
└── README.md

