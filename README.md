# CUDA RoPE Kernel

基于 C++ / CUDA 实现的 FP32 Rotary Positional Embedding（RoPE）算子。

当前版本提供：

* CPU Reference
* CUDA Naive baseline
* CPU / GPU 正确性对齐
* CPU Reference vs CUDA Naive benchmark
* interleaved RoPE 布局
* partial RoPE
* GQA / MQA 兼容形状

当前 CUDA kernel 是后续 Q/K fusion、`float2` 向量化与 FP16/BF16 优化的性能基线。

---

## 1. 算子定义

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

RoPE 对每个 head 中相邻两维组成的 pair 做二维旋转：

```text
(x[0], x[1])
(x[2], x[3])
(x[4], x[5])
...
```

对某个 pair `(x0, x1)`：

```text
y0 = x0 * cos(angle) - x1 * sin(angle)
y1 = x0 * sin(angle) + x1 * cos(angle)
```

其中旋转角度由 token 的绝对位置和当前维度 pair 的频率共同决定。

---

## 2. cos / sin Cache

预计算 cache 的布局：

```text
cos_cache[S, rotary_dim / 2]
sin_cache[S, rotary_dim / 2]
```

每个 token position 的所有 batch、所有 head 共用同一行 `cos/sin`。

支持绝对位置偏移：

```text
position = position_offset + s
```

因此同一套接口可用于：

```text
Prefill:
position_offset = 0

Decode:
position_offset = 已存在 KV Cache 的 token 数
```

---

## 3. 当前实现

### CPU Reference

CPU 版本用于：

* 验证二维旋转公式
* 验证 cache 构建逻辑
* 验证 absolute position
* 作为 CUDA 输出的数值基准

支持原地计算：

```text
input == output
```

### CUDA Naive Baseline

GPU kernel 的线程粒度：

```text
一个线程处理一个相邻维度 pair：

(x[..., 2 * pair], x[..., 2 * pair + 1])
```

总线程任务数：

```text
B * S * H * (D / 2)
```

每个线程执行：

```text
1. 根据 flat thread id 解码 b、s、h、pair
2. 读取一对元素 x0、x1
3. pair 位于 rotary_dim 内：读取 cos/sin 并做旋转
4. 否则：直接复制该 pair
```

当前 kernel 使用：

```text
FP32
256 threads/block
一个单独 kernel 处理一个 Q 或 K 张量
```

---

## 4. GQA / MQA 支持

Q 与 K 的 head 数可以不同：

```text
Q: [B, S, QH, D]
K: [B, S, KVH, D]
```

例如 GQA：

```text
QH  = 32
KVH = 8
```

RoPE 本身只对每个 head 的 `[D]` 维向量做旋转，因此不要求：

```text
QH == KVH
```

---

## 5. 正确性验证

已覆盖：

```text
1. 手动 90° 旋转
2. CPU 原地计算
3. position_offset / absolute position
4. GPU 与 CPU Reference 对齐
5. QH != KVH 的 GQA shape
6. rotary_dim < D 时尾部维度保持不变
7. 常见 Prefill shape:
   B=1, S=2048, H=32, D=128, rotary_dim=128
```

实测最大绝对误差：

```text
GPU Q vs CPU Q:       1.192093e-07
GPU K vs CPU K:       9.536743e-07
GPU Prefill vs CPU:   1.907349e-06
```

---

## 6. 编译与运行

### NVIDIA A40

```bash
nvcc -O3 -std=c++17 -arch=sm_86 main.cu rope_kernel.cu -o rope_test
```

### 正确性测试

```bash
./rope_test
```

### CPU vs CUDA Naive Benchmark

```bash
./rope_test --bench
```

---

## 7. Benchmark 设置

测试环境：

```text
GPU: NVIDIA A40
编译参数: -O3 -std=c++17 -arch=sm_86
CPU: 单线程 rope_interleaved_cpu
GPU: 单个 rope_naive_kernel
```

计时范围：

```text
包含：
- CPU Reference 的 RoPE 计算
- CUDA kernel 执行

不包含：
- cos/sin cache 构建
- cudaMalloc / cudaFree
- Host-to-Device 拷贝
- Device-to-Host 拷贝
```

每次 benchmark 只处理一个 Q 或 K 张量，不包含 Q/K fusion。

---

## 8. CPU Reference vs CUDA Naive

| 场景             | Shape `[B,S,H,D]` | CPU Reference |  CUDA Naive | CPU / CUDA |
| -------------- | ----------------- | ------------: | ----------: | ---------: |
| Decode         | `[1,1,32,128]`    |   0.002869 ms | 0.002917 ms |     0.984x |
| Prefill S=128  | `[1,128,32,128]`  |   0.267775 ms | 0.005105 ms |     52.45x |
| Prefill S=512  | `[1,512,32,128]`  |   1.026568 ms | 0.032813 ms |     31.29x |
| Prefill S=2048 | `[1,2048,32,128]` |   4.154479 ms | 0.121510 ms |     34.19x |

### 结果分析

Decode 场景下：

```text
B=1, S=1, H=32, D=128
```

总计算量很小，CUDA kernel launch overhead 已经接近全部开销，因此 CUDA Naive 没有超过单线程 CPU Reference。

Prefill 场景下，随着序列长度增大，GPU 的并行计算能力得到利用：

```text
S=128:  52.45x
S=512:  31.29x
S=2048: 34.19x
```

该结果用于说明 GPU 对较大 token 数量的 RoPE 计算具有明显并行优势。

---

## 9. 项目结构

```text
rope_kernel/
├── main.cu          # 正确性测试、CPU/GPU benchmark
├── rope_kernel.cu   # CPU Reference、CUDA Naive kernel、launcher
├── README.md
└── .gitignore
```

---

## 10. 当前限制

* 仅支持 FP32
* 仅支持 interleaved layout：
  `(x0, x1), (x2, x3), ...`
* 未实现 Q/K fused kernel
* 未使用 `float2` 向量化读写
* 未实现 FP16 `half2`
* 未实现 BF16
* 未集成 PyTorch extension
* 未与 PyTorch / FlashInfer / vLLM 的 RoPE 实现对比
* 未进行 Nsight Compute 分析

---

## 11. 后续优化路线

```text
main
└── CUDA Naive baseline
    ├── feature/rope-qk-fused
    │   └── Q、K 在同一个 kernel 中完成
    ├── feature/rope-float2
    │   └── 使用 float2 向量化读写
    ├── feature/rope-fp16
    │   └── half2 / BF16 实现
    └── feature/rope-profile
        └── Nsight Compute 性能分析
```
