# 虚室生白 (Illmined)

> *“瞻彼阕者，虚室生白，吉祥止止。” ——《庄子·人间世》*

面向 **Apple Silicon 统一内存架构（UMA, MLX + Metal）** 的端侧大语言模型 **免训练双虚室动态稀疏（权重按需驻留 + 动态 KV 留白）与无损自投机加速** 研究与工程仓库。

---

## 核心理念：从“跳过计算”到“双虚室省显存”

在端侧部署大语言模型时，单纯的稠密前向传播（Dense GEMM）和不断膨胀的长上下文 KV Cache 会同时挤爆统一内存与带宽。经过四轮系统性实证与反模式排除，**虚室生白 (Illmined)** 确立了不依赖额外低比特量化凑数、100% 免训练（Training-Free）的端侧推理架构：

1. **读题满血，答题留白（Asymmetric Prefill-Decode）**：在纯虚构知识盲测中我们证实，对 Prefill 施加高比例剪枝会直接摧毁 In-Context Learning（上下文失忆），而在 Decode 使用时序差分（Delta Sparsity）会引发误差滚雪球崩溃。因此所有路线严格遵守 **100% 满血 Dense Prefill + 绝对激活/注意力引导的物理留白**，并硬性保护 **位置 0 BOS 注意力汇**。
2. **双虚室联动（Dual-Emptiness Synergy）**：
   - **权重空间动态虚室（`streaming_expert/`）**：将稠密 FFN 离线按共激活特征聚为 **64 通道原生 4-bit 对齐微专家分片**，冷启动仅加载基础骨架，通过 macOS `F_NOCACHE` + `os.pread` 逐层流式满血读题、当场按输出贡献 + 在线最小二乘残差缩放 `α_l` + ChatML 通用先验截取活跃子网驻留，**Peak UMA 与常驻权重显存同步物理下降 `30.8%–35.6%`**，并支持多轮跨话题热唤醒。
   - **记忆空间动态虚室（`kv_sparsity/`）**：解耦逻辑 RoPE 位置与物理缓存长度（`SparseKVCache`），通过零 $O(L^2)$ 观察窗 GQA 逐头打分 + 1D 实体池化 + BOS 锚定 + PyramidKV 逐层预算，物理驱逐 **`75%–81%`** 冗余历史 KV，在 `32K` 长上下文下直接净省 **`3.59 GB` 活跃显存**并提速 **`3.15×`**。
3. **无损自投机加速（`self_speculative/`）**：定位 Apple Silicon MLX 4-bit `qmm` 在 **`L=5 → L=6`（+76%~+85%）** 的 32-row Tiled 内核断崖，固化零开销 Suffix N-gram PLD（`min_ngram=4, max_draft_tokens=4`，严格锁在 `L ≤ 5` 甜区），在 `Qwen3-8B` 与 `Gemma-4-E4B-it` 上实现 **100% 无损提速（最高 `1.56×` / `100.8 tok/s`）**，并以 `SafeRotatingKVCache` 根治混合滑动窗口模型的长文本投机 KV 泄漏。

---

## 核心实证战报（Apple M2 Max, 64 GB UMA, `MLX 0.31.2`）

### 1. 双虚室合体（`Qwen/Qwen3-8B` Q4 g64, `8K` 长上下文）

| 配置（`8K` 上下文） | 常驻权重 | KV Cache | **Active UMA** | **Peak UMA** | **8K 虚构捞针召回** | Decode 速度 |
|---|---:|---:|---:|---:|---:|---:|
| Full Q4 + Full KV 基线 | `4.291 GB` | `1,152 MB` | `5.420 GB` | `6.560 GB` | `100.0%` | `40.9 tok/s` |
| **双虚室合体（权重 `0.55` + KV `0.20` + PLD）** | **`3.233 GB`** | **`266 MB` (`-77.6%`)** | **`3.462 GB` (`-1.96 GB / -36.1%`)** | **`3.980 GB` (`-2.58 GB / -39.3%`)** | **`100.0% (7/7)`** | **`55.6 tok/s`** |

> 8K 长上下文运行期的整机活跃显存（`3.462 GB`）甚至比原版 8B **空载权重（`4.291 GB`）还小 `0.83 GB`**。

### 2. 记忆空间动态虚室（`kv_sparsity/`，`Qwen/Qwen3-8B` Q4 g64）

| 场景 | 策略（免训练、零 KV 量化） | 原始 KV | 留白后 KV (峰值 KV) | 整机显存净省 | Decode 提速 | 质量 / 召回 |
|---|---|---:|---:|---:|---:|---|
| **`8K` 虚构大海捞针** | `PyramidKV Post (20%)` | `1,152 MB` | **`230 MB`** (`-80.0%`) | **`-0.90 GB`** Active | **`1.15×–1.20×`** | **`100.0%` 满分** (10/50/90% 全深度) |
| **`20 轮` 长对话 (`12K`)** | `PyramidKV (b=2048)` | `1,720 MB` | **`324 MB`** (`Peak 431 MB`, `-74.9%`) | **`-1.42 GB`** Peak UMA | **`1.23×–1.28×`** | **`88.9%`** 跨 17 轮干扰早期虚构事实 |
| **`32K` 超长上下文** | `PyramidKV Post + PLD` | `4,608 MB` | **`922 MB`** (`-80.0%`) | **`-3.59 GB`** (`-40.8%`) | **`2.71×`** (`14.3 → 37.5`) | 续写 PPL `6.88 → 8.50` |
| **`32K` 超长续写** | `PyramidKV Stream (20%)` | `4,608 MB` | **`922 MB`** (`Peak 1,210 MB`, `-73.7%`) | **`-3.59 GB`** (`-40.8%`) | **`3.15×`** (`14.4 → 44.0`) | 续写 PPL `6.88 → 7.29` (`+0.41`) |

### 3. 权重空间动态虚室（`streaming_expert/`，`Qwen/Qwen3-8B` Q4 g64, `192 × 64ch`）

| 档位 (`keep_ratio`) | 常驻权重 | **Peak UMA** | SSD 流式读题 | **44 事实 Fictional ICL** | **6 题 Open-Gen 复读** | Decode 速度 |
|---|---:|---:|---:|---|---|---:|
| Full Q4 基线 | `4.291 GB` | `5.032 GB` | `0` | `97.7%` (Holdout `100%`, `0` loop) | `0/6` (`D2=0.862`) | `52.0 tok/s` |
| **`keep=0.75`（写作/代码安全档）** | `~3.72 GB` | `~3.97 GB` (`-21.1%`) | `~250 ms` | `≥97.7%` | **`0/6`** (`D2=0.829`) | `52.9 tok/s` |
| **`keep=0.55`（问答/RAG 甜点）** | **`3.233 GB`** | **`3.482 GB` (`-30.8%`)** | **`237 ms`** | **`97.7%` (43/44, `0` loop)** | `4/6` *(慎用于零上下文)* | **`67.7 tok/s` (`+30.2%`)** |
| **`keep=0.45`（极限省显存档）** | **`2.988 GB`** | **`3.242 GB` (`-35.6%`)** | **`279 ms`** | **`90.9%` (40/44, `0` loop)** | `4/6` *(慎用于零上下文)* | **`73.4 tok/s` (`+41.2%`)** |

- **5 轮跨话题热唤醒（`keep=0.55`，中科幻 → 同题追问 → 英考古 → 推理 → 跨轮回溯）**：综合召回 **`95.5% (21/22)`**，T5 跨 3 次切换回溯第 1/3 轮仍达 **`100% (5/5)`**，全程 Peak UMA 封顶 `3.57 GB`。

### 4. 无损 PLD 自投机 & 跨架构验证（`self_speculative/` + `SafeRotatingKVCache`）
- **`Qwen3-8B` Q4 (`min_ngram=4, max_draft_tokens=4`)**：`code_refactor` **`1.311×` (`70.5 tok/s`)**、`rag_icl_en` **`1.226×` (`66.8 tok/s`)**，12/12 组 **100% Bit-Exact**；
- **`Gemma-4-E4B-it` Q4（42L 混合滑动/全局注意力 + 18 层 KV 共享 + PLE）**：复现 `L=5 → L=6 (+76.0%)` `qmm` 内核断崖；高复用场景均值 **`1.292×`**；接入 **`SafeRotatingKVCache`** 后 20 层滑动窗口恒定锁在 **`23.12 MB`**（`4K` 省 `-85.5%`、`32K` 省 `-98.2%`），`code_refactor`（越过 512 窗口）保持 **100% Bit-Exact** 并冲至 **`100.83 tok/s` (`1.559×`)**。

---

## 工程选型边界（诚实避坑指南）

| 任务场景 | 推荐配置 | 明确禁区 |
|---|---|---|
| **长文档问答 / RAG / 代码库检索（`8K–32K+`）** | `streaming_expert (keep=0.55)` + `kv_sparsity (post_prefill 0.20)` + `PLD (L≤5)` | 严禁对末尾提问的盲捞针使用无问题先验的 `chunked_streaming` 盲驱逐 |
| **多轮长对话（`15–30+` 轮）** | `kv_sparsity` 每轮整理（`Always-Score + active_mean + max_decay=0.90`, `b=2048~3072`） | 严禁超预算才首次打分；多轮新段落（`≥64` tok）严禁在残血 MLP 上跑 Prefill |
| **零上下文自由写作 / 严密推理 / 手写代码** | `streaming_expert (keep ≥ 0.75)` + `PLD` | 严禁低于 `keep=0.75`（`keep=0.55` 会导致代码语法碎裂与长文复读） |
| **`32K+` 超长文本续写 / 极限低峰值显存** | `kv_sparsity (chunked_streaming 0.20)` | 严禁在 Prefill 滞留未切片的全序列 `[B, L, V]` `logits` 缓冲 |

---

## 环境配置与快速开始

本项目依赖 Apple Silicon (M1/M2/M3/M4) macOS、`uv` 包管理器与 Python `3.12`：

```bash
# 1. 安装并同步虚拟环境
uv sync

# 2. 运行纯 CPU 核心单元测试（无需 Metal GPU，秒级完成）
.venv/bin/python -m unittest discover -s tests -p "test_*_core.py" -v

# 3. 记忆空间动态虚室（kv_sparsity）长上下文实测
HF_HUB_OFFLINE=1 .venv/bin/python -m kv_sparsity.eval_long_context \
  --model Qwen/Qwen3-8B --suite multiturn --turns 20 --multiturn-budget 2048
HF_HUB_OFFLINE=1 .venv/bin/python -m kv_sparsity.eval_long_context \
  --model Qwen/Qwen3-8B --suite abba --lengths 8192,16384,32768 --keep-ratios 0.20 --trials 2 --enable-pld

# 4. 权重空间动态虚室（streaming_expert）导出分片库 + 5 维与 8K 双虚室评测
HF_HUB_OFFLINE=1 .venv/bin/python -m streaming_expert.exporter \
  --model Qwen/Qwen3-8B --output streaming_expert/outputs/stores/qwen3_8b_e192_coact_q4 \
  --expert-width 64 --protect-first 4 --protect-last 1 --calib-samples 32
HF_HUB_OFFLINE=1 .venv/bin/python -m streaming_expert.eval_streaming \
  --store streaming_expert/outputs/stores/qwen3_8b_e192_coact_q4 --base-model Qwen/Qwen3-8B \
  --suite all --keep-ratios 0.55,0.45 --dual-context-len 8192 --kv-keep-ratio 0.20 --enable-pld

# 5. 无损 PLD 自投机 ABBA 基准（L<=5 MLX 甜区）
HF_HUB_OFFLINE=1 .venv/bin/python -m self_speculative.benchmark --model Qwen/Qwen3-8B
```

---

## 仓库模块导引

- **`streaming_expert/`**：Milestone 4 方向 1 — 64 通道原生 4-bit 共激活微专家磁盘分片（`F_NOCACHE` + `os.pread`）、流式满血读题、在线 `α_l` 残差缩放、跨话题热唤醒与双虚室评测。
- **`kv_sparsity/`**：Milestone 4 方向 2 — RoPE/物理长度解耦 `SparseKVCache`、Gemma-4 `SafeRotatingKVCache`、零 $O(L^2)$ 观察窗 GQA 逐头留白、PyramidKV 与虚构大海捞针/多轮压测套件。
- **`self_speculative/`**：Milestone 2 — 共享 KV 事务回滚无损自投机引擎、Suffix N-gram PLD（`L ≤ 5`）、M2 Max `qmm` 悬崖物理探针与 ABBA 配对测速。
- **`structural_pruning/`**：Milestone 1 & 3 — 64 对齐三维物理结构剪枝（FFN + GQA + 删层 + Residual Putri 岭回归 + Gemma-4 GeGLU 适配）与防噪五维评测基座。
- **`dynamic_sparsity/` & `dynamic_sparsity_1d/`**：早期探索 — 2D 分块动态绝对稀疏（自定义 Metal Bitonic-Sort 内核）与 1D Balanced KMeans 行列动态稀疏。
- **`contextual_sparsity/` & `clustered_moe/`**：早期原型 — 上下文感知物理切片与 `MacMoE` 粗粒度聚类专家路由（已演进融合为 `streaming_expert/`）。
- **`weight_clustering/` & `utils/` & `docs/` & `tests/`**：离线校准语料构建、通用 `Checkpointer`、架构设计文档及 CPU/Metal 自动化测试套件。
