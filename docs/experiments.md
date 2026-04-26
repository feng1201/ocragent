# 实验指南 (Experiment Guide)

> 本文档记录所有方法（我们的模型 + 4 个 baseline）的运行命令、超参数配置、数据集说明、消融实验方案和完整对比实验方案。

---

## 1. 数据集

| 数据集 | 文件路径 | 训练集 (val) | 测试集 (test) | 文本语言 | 平均长度 |
|--------|----------|-------------|-------------|---------|---------|
| DailyMail | `dataset_builder/data/splits/dailymail_*.jsonl` | 100 条 | 100 条 | English | ~800 chars |
| ArXiv | `dataset_builder/data/splits/arxiv_*.jsonl` | 93 条 | 92 条 | English | ~1200 chars |

- 每条记录 JSON 字段：`id`, `source`, `text`, `reference_summary`, `word_count`, `char_count`, `token_count` 等
- 训练/验证集 (`*_val.jsonl`) 用于 DeepSC/SCHARQ 的模型训练
- 测试集 (`*_test.jsonl`) 用于所有方法的评估
- 两个数据集独立评估，最终汇总对比

---

## 2. 评估指标

| 指标 | 说明 | 计算方式 |
|------|------|---------|
| **ROUGE-L (F1)** | 解码正确率 / 语义保真度 | `rouge_score` 库, F-measure |
| **压缩比 (CR)** | 文本压缩效率 | `text_tokens / visual_tokens`（我们的方法）或等效比率 |
| **延迟 (Latency)** | 单条记录端到端耗时 | wall-clock time (秒) |

---

## 3. SNR 配置

所有方法统一在以下 3 个 SNR 等级下评估：

| SNR (dB) | 信道质量 | 我们的方法 (图像信道) | Baseline (各自信道) |
|----------|---------|---------------------|-------------------|
| **15** | 差 | JPEG q=48, noise σ=18, blur σ=1.0 | AWGN / BSC 对应参数 |
| **20** | 中 | JPEG q=65, noise σ=10, blur σ=0.6 | AWGN / BSC 对应参数 |
| **25** | 好 | JPEG q=80, noise σ=5, blur σ=0.3 | AWGN / BSC 对应参数 |

---

## 4. 方法说明与运行命令

### 4.1 我们的方法: Decoder+Verifier (DeepSeek-OCR + GLM-4.7)

**架构：**
- Decoder Agent: DeepSeek-OCR（本地 VLM, 6.3GB, `/root/OCR/DeepSeek-OCR`）
- Verifier Agent: GLM-4.7（SiliconFlow API, 纯文本验证）
- Pipeline: 文本 → 渲染图像 → 信道噪声 → OCR 解码 → 验证 → 接受/恢复/拒绝

**核心超参数：**

| 参数 | 值 | 说明 |
|------|-----|------|
| `font_size` | 20 | 渲染字体大小 |
| `margin` | 30 | 页面边距 (px) |
| `line_spacing` | 6 | 行间距 (px) |
| `page_dpi` | 200 | 渲染 DPI |
| `base_size` | 640 | VLM 基础图像尺寸 |
| `image_size` | 640 | VLM 输入尺寸 |
| `max_num` | 4 | 动态预处理最大切片数 (→ 1×2 布局, ~331 tokens) |
| `max_new_tokens` | 1024 | 解码器最大生成 token |
| `temperature` | 0.0 | 解码器温度 (贪心) |
| `accept_threshold` | 0.65 | 验证器接受阈值 |
| `reject_threshold` | 0.40 | 验证器拒绝阈值 |
| `verifier_model` | `Pro/zai-org/GLM-4.7` | 验证器模型 |
| `verifier_max_tokens` | 512 | 验证器最大输出 |

**运行命令：**

```bash
# 完整实验 (两个数据集, 3 个 SNR, 所有测试集)
cd /root/OCR
python scripts/run_demo.py \
    --n-records 100 \
    --snr-levels 15 20 25 \
    --model-path /root/OCR/DeepSeek-OCR \
    --seed 42

# 消融: Decoder-Only (不调用 verifier, 仅用 decoded_1)
# 无需单独运行 — run_demo.py 自动记录 decoded_1 和 decoded_final
# 消融对比通过 metrics.json 中的 decode_accuracy_no_verifier vs decode_accuracy_with_verifier 实现

# 恢复运行 (断点续传)
python scripts/run_demo.py \
    --n-records 100 \
    --snr-levels 15 20 25 \
    --model-path /root/OCR/DeepSeek-OCR \
    --seed 42 \
    --resume
```

**输出目录：** `output/demo_results/`, `output/demo_tables/`, `output/demo_figures/`

---

### 4.2 Baseline A: DeepSC (Transformer JSCC)

**论文：** Xie et al., "Deep Learning Enabled Semantic Communication Systems," IEEE TSP, 2021.

**架构：** text → word embedding → Transformer encoder → channel symbols → AWGN → Transformer decoder → text

**核心超参数：**

| 参数 | 值 | 说明 |
|------|-----|------|
| `d_model` | 128 | Transformer 隐藏维度 |
| `nhead` | 8 | 注意力头数 |
| `num_layers` | 4 | Transformer 层数 |
| `channel_dim` | 16 | 信道符号维度 |
| `max_len` | 256 | 最大序列长度 |
| `epochs` | 80 | 训练轮数 |
| `batch_size` | 4 | 批大小 |
| `lr` | 1e-3 | 学习率 |
| `train_snr` | 10.0 | 训练时 SNR (dB) |
| `vocab min_freq` | 2 | 词汇表最低频率 |

**运行命令：**

```bash
cd /root/OCR

# 单独运行 DeepSC
python baseline/deepsc.py \
    --n-records 50 \
    --snr-levels 15 20 25 \
    --max-len 256 \
    --epochs 80 \
    --train-snr 10.0

# 通过统一入口运行
python baseline/run_all_baselines.py \
    --method deepsc \
    --n-records 50 \
    --snr-levels 15 20 25 \
    --epochs 80
```

**输出：** `output/baseline_results/deepsc_snr_*dB.jsonl`

---

### 4.3 Baseline B: LLM-SC (LLM 语义压缩)

**论文：** Wang et al., "Large-Language-Model Enabled Semantic Communication Systems," Applied Sciences, 2025; Gilbert et al., "Semantic Compression With Large Language Models," SNAMS, 2023.

**架构：** text → LLM 语义压缩 → compressed text → BSC 信道 (字符级噪声) → LLM 语义重建 → text

**核心超参数：**

| 参数 | 值 | 说明 |
|------|-----|------|
| `model` | `Pro/zai-org/GLM-4.7` | LLM 模型 (SiliconFlow API) |
| `temperature` | 0.0 | 生成温度 |
| `max_tokens` | 2048 | 最大输出 token |
| `target_ratio` | 55%-70% | 压缩目标长度比例 |
| 信道类型 | BSC (字符级) | SNR → BER 分段线性映射 |
| `rate_limit_delay` | 3s | API 调用间隔 |

**SNR → BER 映射：**

| SNR (dB) | BER (字符错误率) | 效果 |
|----------|-----------------|------|
| 25 | 0.005 | ~4% 字符损坏 |
| 20 | 0.03 | ~20% 字符损坏 |
| 15 | 0.08 | ~50% 字符损坏 |

**运行命令：**

```bash
cd /root/OCR

# 单独运行 LLM-SC
python baseline/llm_sc.py \
    --n-records 50 \
    --snr-levels 15 20 25

# 通过统一入口
python baseline/run_all_baselines.py \
    --method llm_sc \
    --n-records 50 \
    --snr-levels 15 20 25
```

**注意：** 需要 API 访问，每条记录调用 2 次 API（压缩 + 重建），有 3s 间隔限速。

**输出：** `output/baseline_results/llm_sc_snr_*dB.jsonl`

---

### 4.4 Baseline C: KG-SC (知识图谱语义通信)

**论文：** Zhou et al., "Cognitive Semantic Communication Systems Driven by Knowledge Graph," IEEE TCOM, 2024.

**架构：** text → 三元组提取 (NER + 关系) → KG 编码 → 向量化 → AWGN → KG 语义对齐纠错 → 三元组重建 → text

**核心超参数：**

| 参数 | 值 | 说明 |
|------|-----|------|
| 向量维度 | 48 | 每个三元组编码为 48-dim float 向量 |
| KG similarity threshold | 0.3 | 三元组匹配阈值 |
| 信道类型 | AWGN | 直接对向量加高斯噪声 |
| 无需训练 | — | 基于规则的方法 |

**SNR → 三元组错误率映射：**

| SNR (dB) | 三元组错误率 |
|----------|-------------|
| 25 | 5% |
| 20 | 15% |
| 15 | 25% |

**运行命令：**

```bash
cd /root/OCR

# 单独运行 KG-SC
python baseline/kg_sc.py \
    --n-records 50 \
    --snr-levels 15 20 25

# 通过统一入口
python baseline/run_all_baselines.py \
    --method kg_sc \
    --n-records 50 \
    --snr-levels 15 20 25
```

**输出：** `output/baseline_results/kg_sc_snr_*dB.jsonl`

---

### 4.5 Baseline D: SCHARQ (语义 HARQ)

**论文：** Jiang et al., "Deep Source-Channel Coding for Sentence Semantic Transmission with HARQ," IEEE TCOM, 2022.

**架构：** text → 句子分割 → per-sentence Transformer encoder → codeword → AWGN → decoder → Sim32 检测 → HARQ 重传 → text

**核心超参数：**

| 参数 | 值 | 说明 |
|------|-----|------|
| `d_model` | 64 | Transformer 隐藏维度 |
| `nhead` | 4 | 注意力头数 |
| `num_layers` | 2 | Transformer 层数 |
| `codeword_dim` | 32 | 句子码字维度 |
| `sent_max_len` | 64 | 句子最大 token 长度 |
| `epochs` | 60 | 训练轮数 |
| `batch_size` | 8 | 批大小 |
| `lr` | 1e-3 | 学习率 |
| `train_snr` | 10.0 | 训练 SNR (dB) |
| `max_harq_rounds` | 3 | 最大 HARQ 重传次数 |
| `sim_threshold` | 0.7 | Sim32 接受阈值 |

**运行命令：**

```bash
cd /root/OCR

# 单独运行 SCHARQ
python baseline/scharq.py \
    --n-records 50 \
    --snr-levels 15 20 25 \
    --sent-max-len 64 \
    --epochs 60 \
    --train-snr 10.0 \
    --max-harq-rounds 3

# 通过统一入口
python baseline/run_all_baselines.py \
    --method scharq \
    --n-records 50 \
    --snr-levels 15 20 25 \
    --scharq-epochs 60
```

**输出：** `output/baseline_results/scharq_snr_*dB.jsonl`

---

## 5. 统一运行所有 Baseline

```bash
cd /root/OCR

# 运行所有 4 个 baseline, 每个数据集 50 条, 3 个 SNR
python baseline/run_all_baselines.py \
    --method all \
    --n-records 50 \
    --snr-levels 15 20 25 \
    --epochs 80 \
    --scharq-epochs 60

# 输出:
#   output/baseline_results/*.jsonl       (每个方法×SNR 的详细结果)
#   output/baseline_results/baseline_summary.csv  (汇总对比表)
```

---

## 6. 实验方案

### 6.1 消融实验 (Ablation Study)

目的：验证 Verifier Agent 的有效性。

| 配置 | 说明 |
|------|------|
| **Decoder-Only** | 仅 DeepSeek-OCR 解码，无验证器（使用 `decoded_1`） |
| **Decoder+Verifier** | 完整 Pipeline（使用 `decoded_final`） |

- 两个配置共享同一次推理（`run_demo.py` 同时记录 `decoded_1` 和 `decoded_final`）
- 对比维度：ROUGE-L, 接受率, 恢复率, 验证器评分
- 在全部 3 个 SNR × 2 个数据集上进行

### 6.2 完整对比实验 (Full Comparison)

在 2 个数据集 × 3 个 SNR 上运行所有方法：

| 方法 | 类型 | 需要训练 | 需要 API | 预估耗时/50条 |
|------|------|---------|---------|--------------|
| Ours (Decoder+Verifier) | VLM+LLM | 否 (预训练) | 是 (Verifier) | ~60 min |
| Ours (Decoder-Only) | VLM | 否 | 否 | 同上 (共享) |
| DeepSC | Transformer JSCC | 是 (80 epochs) | 否 | ~15 min |
| LLM-SC | LLM 压缩/重建 | 否 | 是 (×2/条) | ~90 min |
| KG-SC | 知识图谱 | 否 | 否 | ~2 min |
| SCHARQ | JSCC + HARQ | 是 (60 epochs) | 否 | ~20 min |

### 6.3 结果表格模板

**Table 1: ROUGE-L (%) 对比**

| 方法 | DailyMail ||| ArXiv |||
| | 15 dB | 20 dB | 25 dB | 15 dB | 20 dB | 25 dB |
|------|-------|-------|-------|-------|-------|-------|
| Ours (Decoder+Verifier) | | | | | | |
| Ours (Decoder-Only) | | | | | | |
| DeepSC | | | | | | |
| LLM-SC | | | | | | |
| KG-SC | | | | | | |
| SCHARQ | | | | | | |

**Table 2: 压缩比 对比**

| 方法 | 压缩比 | 说明 |
|------|--------|------|
| Ours | ~2.1x | text_tokens / visual_tokens |
| DeepSC | ~1.0x | text_tokens / encoded_seq_len |
| LLM-SC | ~1.5x | original_len / compressed_len |
| KG-SC | ~0.3x | original_chars / symbol_bytes |
| SCHARQ | ~1.0x | text_tokens / codeword_symbols |

---

## 7. 运行顺序

建议的实验执行顺序：

```bash
# Step 1: 运行我们的方法 (包含消融数据)
python scripts/run_demo.py --n-records 100 --snr-levels 15 20 25 --seed 42

# Step 2: 运行本地 baseline (无 API, 可并行)
python baseline/deepsc.py --n-records 50 --snr-levels 15 20 25 --epochs 80 &
python baseline/kg_sc.py --n-records 50 --snr-levels 15 20 25 &
python baseline/scharq.py --n-records 50 --snr-levels 15 20 25 --epochs 60 &
wait

# Step 3: 运行 API baseline (有速率限制)
python baseline/llm_sc.py --n-records 50 --snr-levels 15 20 25

# Step 4: 汇总
python baseline/run_all_baselines.py --method all --n-records 50 --snr-levels 15 20 25
```

---

## 8. 环境要求

| 组件 | 版本/配置 |
|------|----------|
| Python | 3.10+ |
| PyTorch | 2.5.0+cu124 |
| GPU | CUDA (DeepSeek-OCR 需要 ~6.3GB VRAM) |
| `rouge-score` | pip install rouge-score |
| `openai` | 2.30.0 |
| `transformers` | 最新 |
| `matplotlib` | 用于图表生成 |
| API | SiliconFlow (api.siliconflow.cn) GLM-4.7 |
