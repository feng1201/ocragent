# 实验步骤计划

**创建日期：** 2026-04-01
**状态：** 待审核

---

## 一、实验总览

实验分两大阶段进行，每阶段均在两个数据集上独立报告结果：

| 数据集 | 测试集记录数 | 平均词数 | 平均 Token 数 | 文本特点 |
|--------|------------|---------|-------------|---------|
| CNN/DailyMail | 100 条 | 594 词 | 743 tokens | 长文本新闻报道，叙事性强 |
| arXiv | 92 条 | 176 词 | 240 tokens | 短文本学术摘要，信息密度高 |
| **合计** | **192 条** | — | — | — |

**实验阶段：**
1. **第一阶段：消融实验** — 验证 Verifier Agent 的有效性
2. **第二阶段：Baseline 全量对比实验** — 4 个 baseline 与我们方法的全面对比

---

## 二、评估指标

| 指标 | 定义 | 用途 |
|------|------|------|
| **ROUGE-L (F1)** | 最长公共子序列 F1，衡量重建文本与原文的语义保真度 | 核心指标，所有方法统一评估 |
| **压缩比** | 原始文本 token 数 / 传输 token(或符号)数 | 衡量通信效率 |
| **接受率** | 被 Verifier 接受的记录占比 | 仅适用于含 Verifier 的方法 |
| **接受记录 ROUGE-L** | 仅计算被接受记录的平均 ROUGE-L | 衡量可靠输出的质量下界 |
| **拒绝率** | 被 Verifier 拒绝的记录占比 | 衡量系统对低质量输出的过滤能力 |
| **垃圾过滤率** | ROUGE-L < 20% 的垃圾输出被正确拒绝的比例 | 衡量 Verifier 的安全保障能力 |
| **恢复触发率** | 触发恢复机制的记录占比 | 衡量闭环恢复的使用频率 |
| **恢复成功率** | 恢复后质量提升的记录占恢复总数的比例 | 衡量恢复机制的有效性 |
| **Verifier Score** | Verifier 的 4 维加权评分 (0-1)，含 consistency/completeness/faithfulness/readability | 衡量 Verifier 对输出质量的感知 |
| **平均 API 调用数** | 每条记录的 Verifier API 调用次数 | 衡量系统开销 |

---

## 三、第一阶段：消融实验

### 3.1 实验目的

证明 Verifier Agent 在各种条件下的有效性：
- 无论有无信道噪声，Verifier 都能提升系统输出质量
- Verifier 的核心价值是**可靠性保障**：过滤垃圾输出，保证接受输出的质量下界

### 3.2 消融条件设置

| 消融组 | 编号 | 条件 | 说明 |
|--------|------|------|------|
| **Decoder-Only** | A1 | 无 Verifier，直接输出 decoded_1 | 基准（无质量控制） |
| **Decoder+Verifier** | A2 | 启用 Verifier，accept/reject/recovery | 完整系统 |

**SNR 水平（5 级）：**

| SNR (dB) | 信道条件 | 说明 |
|-----------|---------|------|
| Clean (∞) | 无噪声 | 验证无噪声下 Verifier 是否仍有价值 |
| 25 | 轻微噪声 | 近乎理想信道 |
| 20 | 中等噪声 | 标准工作条件 |
| 15 | 较强噪声 | 有挑战的工作条件 |
| 12 | 边界噪声 | 安全范围边界 |

### 3.3 消融实验数据量

| 数据集 | 记录数 | SNR 水平 | 消融组 | 总推理次数 |
|--------|--------|---------|--------|-----------|
| CNN/DailyMail | 100 | 5 | 2 (但 Decoder-Only 从同一次推理提取) | 100 × 5 = 500 |
| arXiv | 92 | 5 | 2 (同上) | 92 × 5 = 460 |
| **合计** | **192** | **5** | — | **960 次推理** |

**注意：** Decoder-Only 结果可从 Decoder+Verifier 推理的 `decoded_1` 字段直接提取，无需单独运行。因此实际只需运行一遍 Decoder+Verifier 管线。

### 3.4 预计耗时

| 步骤 | 耗时估算 | 说明 |
|------|---------|------|
| DeepSeek-OCR 模型加载 | ~2 分钟 | 一次性，6.3GB 权重加载到 GPU |
| 单条记录推理 (渲染+信道+解码+验证) | ~15-30 秒 | 含 1-2 次 API 调用 |
| CNN/DailyMail 100 条 × 5 SNR | ~1.5-2.5 小时 | 500 次推理 |
| arXiv 92 条 × 5 SNR | ~1-1.5 小时 | 460 次推理（文本较短） |
| **总计** | **~3-4 小时** | 支持 --resume 断点续传 |

### 3.5 消融实验预期输出表

**表 A：CNN/DailyMail 消融 (100 条)**

| SNR (dB) | Decoder-Only ROUGE-L | +Verifier 接受 ROUGE-L | 接受率 | 拒绝率 | 垃圾过滤率 | 恢复触发率 |
|-----------|---------------------|----------------------|--------|--------|-----------|-----------|
| Clean | ? | ? | ? | ? | ? | ? |
| 25 | ? | ? | ? | ? | ? | ? |
| 20 | ? | ? | ? | ? | ? | ? |
| 15 | ? | ? | ? | ? | ? | ? |
| 12 | ? | ? | ? | ? | ? | ? |

**表 B：arXiv 消融 (92 条)** — 同上格式

**表 C：全数据集汇总 (192 条)** — 同上格式

### 3.6 消融实验运行命令

```bash
# CNN/DailyMail 测试集 (100 条 × 5 SNR)
python scripts/run_demo.py \
  --test-file dataset_builder/data/splits/dailymail_test.jsonl \
  --n-records 100 \
  --snr-levels 999 25 20 15 12 \
  --output-dir output/ablation_results/dailymail/ \
  --resume

# arXiv 测试集 (92 条 × 5 SNR)
python scripts/run_demo.py \
  --test-file dataset_builder/data/splits/arxiv_test.jsonl \
  --n-records 92 \
  --snr-levels 999 25 20 15 12 \
  --output-dir output/ablation_results/arxiv/ \
  --resume
```

*注：SNR=999 模拟无噪声 (Clean) 条件。如 run_demo.py 尚不支持 `--test-file` 参数或 SNR=999，需先进行少量代码适配。*

### 3.7 消融实验需要证明的核心结论

1. **无噪声 (Clean) 条件下：** Verifier 仍有价值
   - Decoder-Only 可能因 OCR 错误产生少量垃圾输出
   - Verifier 能识别并拒绝这些输出，提升平均质量

2. **有噪声条件下：** Verifier 价值更加显著
   - 随着 SNR 降低，Decoder-Only 的垃圾输出比例增加
   - Verifier 过滤垃圾后，接受记录的 ROUGE-L 保持高水平 (>90%)
   - 体现"可靠输出或明确拒绝，杜绝静默失败"的设计理念

3. **两个数据集上均成立：**
   - CNN/DailyMail（长文本新闻）和 arXiv（短文本学术）上 Verifier 均有效
   - 证明方法不依赖特定文本类型

---

## 四、第二阶段：Baseline 全量对比实验

### 4.1 实验目的

将我们的方法与 4 个 baseline 在全部 192 条测试记录上进行全面对比，证明我们方法在 ROUGE-L、压缩比、可靠性等方面的全面优势。

### 4.2 对比方法

| 编号 | 方法 | 类型 | 文件 |
|------|------|------|------|
| B1 | DeepSC | Transformer JSCC | `baseline/deepsc.py` |
| B2 | LLM-SC | LLM 压缩重建 | `baseline/llm_sc.py` |
| B3 | KG-SC | 知识图谱语义通信 | `baseline/kg_sc.py` |
| B4 | SCHARQ | 句子级语义 HARQ | `baseline/scharq.py` |
| **Ours-D** | **Decoder-Only** | **图像分词 (消融)** | `scripts/run_demo.py` |
| **Ours-DV** | **Decoder+Verifier** | **图像分词+双Agent** | `scripts/run_demo.py` |

### 4.3 SNR 水平

Baseline 对比使用 3 个 SNR 水平：**15, 20, 25 dB**

### 4.4 数据量

| 数据集 | 记录数 | 方法数 | SNR 水平 | 总评估条目 |
|--------|--------|--------|---------|-----------|
| CNN/DailyMail | 100 | 6 | 3 | 1,800 |
| arXiv | 92 | 6 | 3 | 1,656 |
| **合计** | **192** | **6** | **3** | **3,456** |

### 4.5 各 Baseline 运行说明与预计耗时

**B1: DeepSC (需 GPU 训练)**

| 步骤 | 说明 | 耗时 |
|------|------|------|
| 词汇表构建 | 从全部 385 条记录构建 | <1 分钟 |
| 模型训练 | 80 epoch, 验证集 193 条, max_len=256 | ~5 分钟 |
| 评估 | 192 条 × 3 SNR = 576 次解码 | ~2 分钟 |
| **小计** | | **~8 分钟** |

**B2: LLM-SC (需 API 调用)**

| 步骤 | 说明 | 耗时 |
|------|------|------|
| 语义压缩 | 192 条 × 1 次 API | ~15 分钟 |
| 信道模拟 | 本地计算，极快 | <1 分钟 |
| 语义重建 | 192 条 × 3 SNR × 1 次 API | ~45 分钟 |
| **小计** | | **~60 分钟** |

*注：受 API 速率限制 (20 req/min)，每条记录间需等待 3 秒。可优化为先缓存压缩结果再并行评估各 SNR。*

**B3: KG-SC (纯本地计算)**

| 步骤 | 说明 | 耗时 |
|------|------|------|
| 三元组抽取 + KG 构建 | 192 条文本 | ~3 分钟 |
| 信道模拟 + KG 纠错 + 重建 | 192 × 3 SNR | ~5 分钟 |
| **小计** | | **~8 分钟** |

**B4: SCHARQ (需 GPU 训练)**

| 步骤 | 说明 | 耗时 |
|------|------|------|
| 句子分割 + 词汇表构建 | 从验证集句子构建 | ~1 分钟 |
| 模型训练 | 60 epoch, sent_max_len=64 | ~5 分钟 |
| 评估 (含 HARQ 重传) | 192 条 × 3 SNR | ~5 分钟 |
| **小计** | | **~11 分钟** |

**总计耗时估算：**

| 阶段 | 耗时 |
|------|------|
| 第一阶段：消融实验 | ~3-4 小时（主要是 API 调用） |
| 第二阶段：Baseline 对比 | ~1.5 小时（LLM-SC 的 API 调用为瓶颈） |
| **全部** | **~5 小时** |

### 4.6 Baseline 对比运行命令

```bash
# 方案一：一键运行全部 baseline (192 条 × 3 SNR)
python baseline/run_all_baselines.py \
  --n-records 192 \
  --snr-levels 15 20 25 \
  --epochs 80 \
  --scharq-epochs 60 \
  --output-dir output/baseline_results/

# 方案二：分数据集运行（推荐，便于监控）
# CNN/DailyMail
python baseline/run_all_baselines.py \
  --test-file dataset_builder/data/splits/dailymail_test.jsonl \
  --n-records 100 --snr-levels 15 20 25 \
  --output-dir output/baseline_results/dailymail/

# arXiv
python baseline/run_all_baselines.py \
  --test-file dataset_builder/data/splits/arxiv_test.jsonl \
  --n-records 92 --snr-levels 15 20 25 \
  --output-dir output/baseline_results/arxiv/
```

*注：如 run_all_baselines.py 尚不支持 `--test-file` 参数，需先进行代码适配。*

### 4.7 预期输出表

**表 D：CNN/DailyMail Baseline 对比 (100 条)**

| 方法 | 压缩比 | SNR=15dB | SNR=20dB | SNR=25dB |
|------|--------|---------|---------|---------|
| DeepSC | ~2.5x | ? | ? | ? |
| SCHARQ | ~2x | ? | ? | ? |
| KG-SC | ~3-5x | ? | ? | ? |
| LLM-SC | ~1.6x | ? | ? | ? |
| Ours (Decoder-Only) | 2.11x | ? | ? | ? |
| **Ours (Decoder+Verifier)** | **2.11x** | **?** | **?** | **?** |

**表 E：arXiv Baseline 对比 (92 条)** — 同上格式

**表 F：全数据集 Baseline 对比 (192 条)** — 同上格式

---

## 五、实验执行顺序

| 序号 | 步骤 | 前置条件 | 预计耗时 |
|------|------|---------|---------|
| 1 | 适配 run_demo.py 支持 `--test-file` 和 Clean SNR | 无 | 30 分钟 |
| 2 | 适配 run_all_baselines.py 支持 `--test-file` 分数据集 | 无 | 30 分钟 |
| 3 | **消融实验：arXiv (92 条 × 5 SNR)** | 步骤 1 | ~1-1.5 小时 |
| 4 | **消融实验：CNN/DailyMail (100 条 × 5 SNR)** | 步骤 1 | ~1.5-2.5 小时 |
| 5 | 消融实验结果分析 + 生成表格/图表 | 步骤 3, 4 | 30 分钟 |
| 6 | **Baseline 训练：DeepSC (80 epoch) + SCHARQ (60 epoch)** | 步骤 2 | ~15 分钟 |
| 7 | **Baseline 评估：DeepSC + KG-SC + SCHARQ (192 条 × 3 SNR)** | 步骤 6 | ~30 分钟 |
| 8 | **Baseline 评估：LLM-SC (192 条 × 3 SNR)** | 步骤 2 | ~60 分钟 |
| 9 | 全量对比结果分析 + 生成表格/图表 | 步骤 7, 8 | 30 分钟 |
| 10 | 将结果填入论文 `tnse_paper/main.tex` | 步骤 5, 9 | 1 小时 |

---

## 六、结果输出目录规划

```
output/
├── ablation_results/              ← 第一阶段：消融实验
│   ├── dailymail/                 ← CNN/DailyMail 消融
│   │   ├── snr_clean.jsonl
│   │   ├── snr_25dB.jsonl
│   │   ├── snr_20dB.jsonl
│   │   ├── snr_15dB.jsonl
│   │   └── snr_12dB.jsonl
│   ├── arxiv/                     ← arXiv 消融
│   │   └── (同上)
│   ├── ablation_summary.csv       ← 消融汇总表
│   └── ablation_figures/          ← 消融图表
│
├── baseline_results/              ← 第二阶段：Baseline 对比
│   ├── dailymail/                 ← CNN/DailyMail baseline
│   │   ├── deepsc_snr_*.jsonl
│   │   ├── llm_sc_snr_*.jsonl
│   │   ├── kg_sc_snr_*.jsonl
│   │   └── scharq_snr_*.jsonl
│   ├── arxiv/                     ← arXiv baseline
│   │   └── (同上)
│   ├── baseline_summary.csv       ← Baseline 汇总表
│   └── baseline_figures/          ← 对比图表
│
└── demo_results/                  ← 已有的小规模实验结果
```
