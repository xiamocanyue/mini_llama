# mini_llama (`m_mini_llam`)

`mini_llama` 是一个面向**学习 LLaMA / Qwen2 风格 Transformer 大模型底层推理原理与性能优化**的轻量级 C++17 + CUDA 推理引擎。

项目不依赖 PyTorch、llama.cpp 等重型推理框架，从零完整实现了 **GGUF v3 加载、BPE/JSON/ASCII Tokenizer、Tensor 与量化线性层（Q8_0 / Q4_0 / Q4_1）、RMSNorm、RoPE（Normal / NeoX）、GQA Attention、SwiGLU MLP、KV Cache + RadixTree 前缀复用、CPU/CUDA 双后端、采样器与 CLI/Chat 交互**，并在基础可运行版本之上逐步落地了多项 CPU/CUDA 推理优化，所有优化均配有可复现的实测数据、独立 Python 数值对齐和 `compute-sanitizer` 安全验证。

---

## 一、核心优化总览（从基础版到优化版）

围绕“朴素单线程 F32 CPU 前向”基线，项目按 **算子加速 → 权重量化 → 缓存复用 → CUDA 设备驻留 → 批量 Prefill 与 GPU 贪心采样** 逐步演进：

| 优化阶段 | 优化内容 | 关键收益（实测数据） |
| --- | --- | --- |
| **1. CPU 并行与 SIMD** | 引入 `ThreadPool`（`ParallelFor`）多线程与 x86_64 `AVX2+FMA` / ARM `NEON` 向量化矩阵乘（`src/matmul_optimized.cpp`） | 替代朴素三重循环 `MatmulNaive`，提升 CPU 线性层吞吐 |
| **2. 权重量化压缩** | 实现按 32 元素分块的 `Q8_0 / Q4_0 / Q4_1` 量化与融合 Linear（CPU + CUDA 双后端，修复 FP16 scale 尾数与次正规数处理） | tiny 单线程下 **Q8_0 压缩 `2.74×` / 提速 `1.40×`**，**Q4_0 压缩 `3.94×` / 提速 `1.93×`** |
| **3. KV Cache 与 RadixTree** | CPU/GPU 分层 KV Cache 避免 Decode 重复投影；`RadixTree` 支持多轮对话公共前缀复用（`src/radix_tree.cpp`） | 消除历史 token 重复计算，缩短多轮交互响应 |
| **4. CUDA 全链路设备驻留与并行 GQA** | Linear（cuBLAS + 量化 kernel）、RMSNorm、RoPE、SwiGLU、GQA Attention、KV Cache 全部驻留显存；`AttentionScoresKernel` 128 线程并行点积 + 树形求和，`AttentionReduceKernel` 两阶段并行安全 Softmax | 真实 `Qwen2-0.5B-Q8_0` 下 `CPU attention fallback = 0`；4090D 对比本地 CPU：**Prefill `28.38×`、Decode `110.04×`** |
| **5. CUDA 批量 Prefill** | 新增 `MINI_LLAMA_CUDA_BATCH_PREFILL=1`，按最多 128 个连续 token 分块执行提示词前向，且仅对最后一个位置计算词表 logits | 同机 T4 热态实测：Prefill 提速 **`2.99× ~ 3.69×`**（1024 tokens 从 `29.04 s` 降至 **`7.87 s`**），短提示词总耗时降 **`33.82%`** |
| **6. GPU 设备端贪心采样** | 新增 `MINI_LLAMA_CUDA_GREEDY=1`，在 GPU 上直接归约求最大 logit 索引，仅回传 1 个 `int32` token ID | 每步 Decode 的 D2H 拷贝从 **`607,744 B` 降至 `4 B`（-99.999%）**，Decode 耗时稳定下降 **`1.87% ~ 3.04%`** |

---

## 二、优化前后实测数据变化

### 2.1 CUDA 批量 Prefill & GPU 贪心采样实测（Colab Tesla T4，同机热态对照）

> **测试环境**：Colab NVIDIA Tesla T4（15 GiB，SM 75，CUDA Toolkit 13.0，Release 构建）  
> **测试模型**：`Qwen2-0.5B-Instruct-Q8_0.gguf`，同一二进制、固定随机种子，共采集 **210 条热态样本**（模型加载与请求上下文初始化单独计时）。两项开关默认关闭作为基线。

#### ① 短提示词四批交叉对照（输入 7 tokens，生成 8 tokens，实际 Decode 7 步）

中文提示词「你好，请用一句话介绍自己。」；每种配置 4 批 × 8 次轮换顺序测试（单位：`ms`）：

| 开关组合 | Prefill p50 | Prefill p95 | 首 Token p50 | Decode p50 | 推理总耗时 p50 | 总耗时变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **逐 token + CPU 采样（基线）** | `182.13` | `195.23` | `182.56` | `185.02` | `368.09` | 基线 |
| **仅开启批量 Prefill** | **`60.97`** | `63.60` | `61.42` | `188.49` | `249.89` | **-32.11%**（Prefill **`2.99×`**） |
| **仅开启 GPU 贪心** | `181.78` | `199.67` | `181.82` | **`179.39`** | `361.55` | -1.78%（Decode **-3.04%**） |
| **两项同时开启** | **`60.57`** | `63.32` | **`60.62`** | `182.80` | **`243.59`** | **-33.82%**（首 Token **`3.01×`**） |

#### ② 不同输入长度的批量 Prefill 加速变化（16 → 1024 tokens）

使用指定数量 BOS token 构造输入（生成 1 token 结束，均使用 CPU 采样，中位耗时）：

| 输入 Token 数 | 每组样本 | 逐 Token 基线（ms） | 批量 Prefill（ms） | 耗时降幅 | 加速比 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `16` | 8 | `414.26` | `122.44` | **-70.44%** | **`3.38×`** |
| `128` | 6 | `3,424.46` | `969.20` | **-71.70%** | **`3.53×`** |
| `512` | 4 | `13,998.77` | `3,863.21` | **-72.40%** | **`3.62×`** |
| `1024` | 3 | `29,037.64` | `7,870.31` | **-72.90%** | **`3.69×`** |

#### ③ GPU 贪心采样对 Decode 与 D2H 传输的影响

固定同一短提示词，关闭批量 Prefill，比较不同 Decode 步数下的阶段中位耗时：

| Decode 步数 | 每组样本 | CPU 采样（ms） | GPU 贪心（ms） | 耗时下降 | 每步 D2H 拷贝变化 |
| ---: | ---: | ---: | ---: | ---: | --- |
| `7` | 32 | `185.02` | `179.39` | **-3.04%** | `607,744 B` → **`4 B`** |
| `32` | 10 | `845.56` | `829.74` | **-1.87%** | `607,744 B` → **`4 B`** |
| `64` | 10 | `1,701.09` | `1,651.83`（约 `38.7 tok/s`） | **-2.90%** | `607,744 B` → **`4 B`** |

> **数值与安全核验**：各对照组生成 token ID 完全一致；真实 Qwen2 8 组固定输入下，逐 token 与批量 CUDA logits 最大绝对误差仅 **`8.08239e-05`**；两项开关同开通过 `compute-sanitizer memcheck`（**0 errors**）。

---

### 2.2 权重量化优化对比（F32 → Q8_0 → Q4_0）

> 测试样本：内置 `models/tiny`，单线程 `RelWithDebInfo`（历史 CPU 基线记录）。

| 权重精度 | 吞吐（tokens/s） | 相对 F32 提速 | 权重压缩比 | 最大 Logits 误差 | 说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| **F32（原生基线）** | `146.31` | `1.00×` | `1.00×`（`0.13 MB`） | `4.47e-8`（vs Python 参考） | 最高精度，内存带宽压力最大 |
| **Q8_0** | `204.75` | **`1.40×`（+39.9%）** | **`2.74×`** | `7.412e-4` | 精度损失极小，明显降低内存占用 |
| **Q4_0** | `282.06` | **`1.93×`（+92.8%）** | **`3.94×`** | `1.308e-2` | 极致压缩与提速，误差相应增大 |

---

### 2.3 真实大模型 CPU → CUDA GPU 方向性对比（RTX 4090 D）

> 使用同一 `Qwen2-0.5B-Instruct-Q8_0.gguf`（507 MiB、290 tensors）、同一中文 prompt（7 输入 tokens）、`temperature = 0`、`seed = 1`、生成 8 tokens。CPU 为本地 14 threads；GPU 为仙宫云 RTX 4090 D（23.54 GiB，SM 8.9，CUDA 12.6，host threads = 1）。

| 指标 | CPU（14 threads，本地） | GPU（RTX 4090 D，云端） | 耗时降幅 | GPU / CPU 加速比 |
| --- | ---: | ---: | ---: | ---: |
| **Prefill（7 tokens）** | `24,886.374 ms`（`0.2815 tok/s`） | `875.680 ms`（`7.99 tok/s`） | **-96.48%** | **`28.38×`**（耗时比 `28.42×`） |
| **Decode（7 steps）** | `14,086.460 ms`（`0.4969 tok/s`） | `128.014 ms`（`54.68 tok/s`） | **-99.09%** | **`110.04×`** |
| **模型加载** | `16,953.077 ms` | `1,831.242 ms` | **-89.20%** | **`9.26×`** |
| **输出一致性** | “我是一个AI，没有个人感受” | “我是一个AI，没有个人感受” | — | **Token 与文本完全一致** |

> *口径说明*：本表为历史单次冷运行方向性对比（跨硬件且线程数不同），用于体现量级差异；同机严格对照请以 2.1 节 T4 热态 `bench` 数据为准。

---

### 2.4 正确性与 CUDA 内存安全验证总览

| 验证项目 | 覆盖范围 | 实测结果 |
| --- | --- | --- |
| **CPU CTest** | Tokenizer、算子、量化边界、KV Cache、前向、Generate/Chat 冒烟 | **7/7 PASS**（ASan/UBSan 同为 **7/7 PASS**） |
| **Python 独立参考对齐** | 2 组 prompt × 20 steps（2,560 logits）逐元素对比 | 最大绝对误差 **`4.470348e-08`**（阈值 `1e-4`），Top-1 **100% 一致** |
| **GPU CTest** | cuBLAS、逐元素算子、Normal/NeoX RoPE、Q8_0/Q4_0/Q4_1 linear、KV Cache、18 组 GQA 边界（`head_dim=7/128/129 × pos=0/4/126/127/128/256`）、tiny F32/Q8_0/Q4_0 对齐 | **2/2 PASS**（合计 `2.78 s`） |
| **Compute Sanitizer** | 核心测试 & 真实生成 `memcheck`、`racecheck`、`synccheck` | **0 errors** |

---

## 三、架构与执行数据流

```mermaid
flowchart LR
  CLI[CLI / Chat 命令] --> Loader[GGUF / JSON 模型与 Tokenizer 加载器]
  Loader --> Quant[Tensor 与 Q8_0 / Q4_0 / Q4_1 量化层]
  Quant --> Forward[Transformer 前向<br/>RMSNorm / RoPE / GQA / SwiGLU]
  Forward --> Cache[KV Cache & RadixTree 前缀缓存]
  Forward --> Backend{计算后端}
  Backend -->|CPU| CPU[ThreadPool + AVX2 / NEON SIMD]
  Backend -->|CUDA| GPU[cuBLAS + 并行 GQA / 批量 Prefill / GPU ArgMax]
  CPU --> Sampler[采样器 Greedy / Temp / Top-k]
  GPU --> Sampler
  Sampler --> CLI
```

```mermaid
sequenceDiagram
  participant U as 用户
  participant C as CLI
  participant L as 加载器
  participant F as 前向推理
  participant K as KV Cache
  participant S as 采样器
  U->>C: 提交 prompt
  C->>L: 加载模型和 tokenizer
  L-->>C: 返回模型和 tokens
  loop Prefill（支持 128-token 分块批量）与 Decode 阶段
    C->>F: 执行前向计算
    F->>K: 写入/读取历史 K 和 V
    K-->>F: 返回 attention 上下文
    F-->>S: 输出 logits（或设备端直接 ArgMax）
    S-->>C: 返回下一个 token
  end
  C-->>U: 实时输出生成文本
```

---

## 四、目录结构

```text
.
├── CMakeLists.txt           # CMake 构建配置（默认 CPU-only，可选 MINI_LLAMA_CUDA=ON）
├── include/                 # 推理引擎头文件（Tensor、量化、GGUF、KV Cache、RadixTree、CUDA 接口）
├── src/                     # 核心实现（CPU SIMD/线程池、CUDA kernels、前向推理、采样器、CLI）
├── test/                    # CPU/CUDA 单元测试、KV Cache、前向与端到端生成/聊天测试
├── python/                  # 独立 Python 参考实现、logits 对齐、CPU/GPU 一键测试与 benchmark 脚本
└── models/
    ├── tiny/                # 内置微型可复现模型（用于快速回归与数值对齐）
    └── chat/                # 真实聊天模型与 tokenizer 目录（如 Qwen2-0.5B-Instruct-Q8_0.gguf）
```

---

## 五、编译、运行与验证

### 环境要求
- CMake ≥ 3.18、支持 C++17 的编译器、Python 3
- 可选 CUDA 后端：受支持的 NVIDIA GPU、CUDA Toolkit 与 `compute-sanitizer`

### CPU 编译与运行

```bash
cmake -S . -B build-cpu -DMINI_LLAMA_CUDA=OFF -DMINI_LLAMA_BUILD_TESTS=ON
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure < /dev/null

# 运行内置 tiny 模型
./build-cpu/mini-llama generate \
  --model models/tiny/model.bin \
  --config models/tiny/model.json \
  --tokenizer models/tiny/vocab.json \
  --backend cpu --prompt "hello" --n-predict 8
```

可执行文件支持 `generate`、`run`、`inspect`、`inspect-gguf` 与 `bench` 子命令（详见 `./build-cpu/mini-llama --help`）。

### 开启 CUDA 优化开关运行示例

```bash
# 开启批量 Prefill 与 GPU 设备端贪心采样
MINI_LLAMA_CUDA_BATCH_PREFILL=1 MINI_LLAMA_CUDA_GREEDY=1 \
  ./build-gpu/mini-llama bench \
  --model models/chat/Qwen2-0.5B-Instruct-Q8_0.gguf \
  --tokenizer models/chat/tokenizer.json \
  --backend cuda --prompt "你好，请用一句话介绍自己。" --n-predict 8
```

### 一键自动化测试

```bash
# CPU 全量验证（构建 + 7 项 CTest + Python logits 逐步对齐）
python3 python/run_cpu_tests.py

# CPU + GPU 完整验证（含真实 GGUF 生成与 compute-sanitizer，按显卡架构指定 --arch）
python3 python/run_all_tests.py --arch 89

# 仅 GPU 验证 / 保留逐步 logits 供排查
python3 python/run_gpu_tests.py --arch 89
python3 python/test_gpu_alignment.py --binary build-gpu/mini-llama --keep-output result/logits
```

---

## 六、后续优化方向（Roadmap）

1. **融合输出层 `lm_head + ArgMax`**：当前 GPU 贪心仍需计算完整词表 logits，下一步融合单 token `lm_head` 与 `ArgMax` 进一步降低 Decode 延迟。
2. **Decode 算子与显存池优化**：引入单行 Q8_0 warp-per-output kernel、残差 Add + RMSNorm / SwiGLU 算子融合、stream-ordered 显存池与 cuBLAS handle 线程级复用。
3. **Tiled Causal Online-Softmax & 权重缓存**：优化长上下文 Prefill Attention，并探索 `--q8-prefill q8|f32|f16|auto` 解量化权重缓存策略。
