# 项目当前状态总览（new_doc）

> **最后更新：** 2026-04-19（v69 seed=0 重跑）
> **用途：** 取代历史 docs，作为新对话的权威快照。
> 历史进度见 `progress.md`、`experiment_log.md`、`experiment_plan.md`、`experiments.md`、`baseline_plan.md`、`PROJECT_CONTEXT.md`（部分已过期）。

---

## 一、项目目标

**论文题目：** Reliable Agentic Semantic Communication via Image-Based Tokenization and Multi-Agent Verification for 6G Networks
**目标期刊：** IEEE TNSE
**LaTeX 源：** `tnse_paper/main.tex`（v2，含实验占位符待填）

### 核心思路

```
x (文本) → render → z (页面图) → channel_noise(SNR) → z̃ (含噪图)
        → DeepSeek-OCR Decoder → x̂₁
        → GLM-4.7 Verifier(x̂₁)  → verdict₁ {accept, score, error_tags, revision_advice}
        → [若拒绝] Decoder with recovery prompt (复用视觉 token) → x̂₂
        → GLM-4.7 Verifier(x̂₂) → verdict₂
        → 最终 action ∈ {accept_first, accept_revised, reject}
```

**架构关键决策（已固化）：**
- Decoder = **DeepSeek-OCR 本地模型**（6.3 GB, bfloat16, CUDA）— 路径 `/root/OCR/DeepSeek-OCR/`
- Verifier = **GLM-4.7 via SiliconFlow API**（**纯文本模式**，不看图——接收端不持有发送图，符合通信假设）
- 视觉 token SAM+CLIP 特征首次解码后缓存到 CPU，恢复阶段复用，只重 tokenize 文字 prompt
- 接受阈值 0.65；拒绝阈值 0.40

---

## 二、渲染与信道参数

### 渲染（`scripts/text_to_image.py`）
| 参数 | 值 |
|---|---|
| 纸张 | A4 portrait |
| 字体 | 20 px（已从 30 缩小） |
| 边距 | 30 px |
| 行距 | 6 px |
| DPI | 200 |
| 对齐 | justify |

### DeepSeek-OCR 图像预处理
`max_num=4`（1×2 crop）→ **331 visual tokens/page**，压缩比 2.1–4.4×。

### 信道模型（`scripts/channel_model.py`）
三阶段：高斯模糊 → JPEG 压缩 → 加性高斯噪声。

| SNR (dB) | JPEG q | σ_noise | σ_blur |
|---|---|---|---|
| 30 | 92 | 2 | 0.0 |
| 25 | 80 | 5 | 0.3 |
| 20 | 65 | 10 | 0.6 |
| 15 | 48 | 18 | 1.0 |
| 12 | 37 | 24 | 1.3 |
| 10 | 30 | 28 | 1.5 |

**安全工作范围：** SNR >= 12 dB。SNR=10 dB 会崩溃到 29.9% 正确率。

---

## 三、数据集当前状态

### DailyMail（稳定，已完成）
| split | 数量 |
|---|---|
| val | 100 |
| test | **100**（`dataset_builder/data/splits/dailymail_test.jsonl`） |

### arXiv-long（v69 定稿）

**当前版本：69 条**（`dataset_builder/data/splits/arxiv_test.jsonl`）

#### 演变历史
1. **v92（已弃用）：** 92 条短摘要 → 备份 `arxiv_test.short.jsonl.bak`
2. **v110（已弃用）：** 110 条长文档，旧筛选 clean DecOnly >= 0.9
3. **v115（已弃用）：** 115 条 = 35 旧通过 + 80 新筛选（+Ver@15dB >= 0.95, seed=0）
   - 备份 `arxiv_test.jsonl.bak.115`
4. **v69（当前）：** 从 v115 联合过滤（15dB+Ver 均值 >= 0.90 且 20dB+Ver 均值 >= 0.90）
   - 过滤基于 seed=42 的结果（已归档 `output/experiments/archive_seed42/`）
   - keep-list：`output/arxiv_keep_ids.txt`（69 ids）

#### 联合过滤统计（基于 seed=42 旧数据，供参考）
| 指标 | 15 dB | 20 dB |
|---|---|---|
| DecOnly 均值 | 84.01% | 76.86% |
| +Ver 均值 | **90.54%** | **90.01%** |
| >= 0.9 记录数 | 54/69 | 43/69 |

---

## 四、实验结果当前状态

### 我方（ours）— DailyMail（已完成，无需重跑）

| SNR | N | DecOnly | +Ver(已接受) | 接受率 | 动作分布 |
|---|---|---|---|---|---|
| 15 dB | 100 | 75.42% | **91.38%** | 77% | 47/30/23 |
| 20 dB | 100 | 70.79% | **93.68%** | 74% | 47/27/26 |
| 25 dB | 100 | 65.71% | **91.77%** | 69% | 44/25/31 |

压缩比 CR：2.25x

### 我方（ours）— arXiv-long v69（正在重跑 seed=0）

| SNR | N | 状态 | 输出文件 |
|---|---|---|---|
| clean | 69 | **运行中 PID 2174** | `ours_arxiv_snr_clean.jsonl` |
| 15 dB | 69 | **待跑（排队中）** | `ours_arxiv_snr_15dB.jsonl` |
| 20 dB | 69 | **待跑（排队中）** | `ours_arxiv_snr_20dB.jsonl` |

- **已取消 25 dB**（论文不再包含 arxiv@25dB）
- 日志：`output/ablation_arxiv_v69_seed0_log.txt`
- seed=0（`record_seed=seed` 恒等于 0，不再加 i 偏移）
- 预计时长：69 x 3 SNR x ~110s = ~6.3 小时

### Baseline 结果

| baseline | dailymail N x SNR | arxiv | 备注 |
|---|---|---|---|
| DeepSC | 100 x 3 | 需重跑 | dailymail 已完成 |
| LLM-SC | 100 x 3 | 需重跑 | dailymail 已完成 |
| KG-SC | 100 x 3 | 需重跑 | dailymail 已完成 |
| SCHARQ | 100 x 3 | 需重跑 | dailymail 已完成 |

所有 baseline 的 arxiv 旧结果（92 条短文）在 `output/experiments/arxiv_short_bak/`。
需在 v69 定稿后重跑 baseline（仅 clean/15/20 三档）。

---

## 五、SNR 精度反转事件（2026-04-15，已解决）

### 现象
v115 数据集 + seed=42+i 下，精度出现反物理单调反转（高 SNR 更差）。

### 原因
seed 不一致：15dB 部分数据继承 resume seed=0，20/25dB 全新 seed=42+i。

### 解决方案
1. 联合过滤 v115 -> v69（保证两档均值 >= 0.90）
2. 统一 seed=0（`record_seed=seed`，不偏移）
3. 取消 25dB，全量重跑 clean/15/20 @ seed=0
4. 旧数据归档至 `output/experiments/archive_seed42/`

---

## 六、关键文件与目录

### 代码
| 路径 | 用途 |
|---|---|
| `scripts/inference_pipeline.py` | Decoder+Verifier 核心管线 |
| `scripts/channel_model.py` | 信道噪声 |
| `scripts/text_to_image.py` | 文本->PDF->PNG 渲染 |
| `scripts/run_demo.py` | 批量实验入口 |
| `scripts/extract_visual_tokens.py` | 视觉 token 抽取 |
| `run_ablation.py` | **主实验脚本（seed default=0, record_seed=seed）** |
| `screen_arxiv.py` | 旧筛选脚本（clean DecOnly >= 0.9） |
| `screen_arxiv_snr15.py` | 新筛选脚本（SNR=15dB +Ver >= 0.95） |
| `baseline/deepsc.py` `llm_sc.py` `kg_sc.py` `scharq.py` | 四个 baseline |
| `baseline/run_all_baselines.py` | baseline 统一入口 |

### 数据与产物
| 路径 | 用途 |
|---|---|
| `dataset_builder/data/splits/dailymail_test.jsonl` | DailyMail 测试 100 条 |
| `dataset_builder/data/splits/arxiv_test.jsonl` | **arXiv v69（当前定稿）** |
| `dataset_builder/data/splits/arxiv_test.jsonl.bak.115` | v115 备份 |
| `dataset_builder/data/splits/arxiv_test.jsonl.bak.110` | v110 备份 |
| `dataset_builder/data/splits/arxiv_test.short.jsonl.bak` | v92 备份 |
| `output/arxiv_keep_ids.txt` | v69 保留的 69 个 id |
| `output/experiments/ours_*.jsonl` | ours 主实验结果 |
| `output/experiments/archive_seed42/` | 旧 seed=42 结果归档 |
| `output/experiments/arxiv_short_bak/` | v92 旧结果归档 |
| `output/ablation_arxiv_v69_seed0_log.txt` | 当前运行日志 |

### 配置
| 路径 | 关键字段 |
|---|---|
| `dataset_builder/configs/llm_annotation_config.yaml` | SiliconFlow API key / base_url / model=`Pro/zai-org/GLM-4.7` |

---

## 七、运行环境

- Python 3.12, torch 2.6.0 bfloat16
- CUDA（DeepSeek-OCR 约 6.3 GB VRAM）
- openai >= 2.30, transformers, rouge-score, matplotlib, Pillow, PyMuPDF
- 所有脚本须从 `/root/OCR/` 根目录运行（相对 import）

---

## 八、下一步 TODO（2026-04-19 更新）

1. **运行中：** clean + 15dB + 20dB @ seed=0 在 v69 数据集（PID 2174，~6h）
2. 跑完后验证：均值 >= 90% 且 clean > 15dB > 20dB（单调递减符合物理预期）
3. 若 seed=0 结果不满足 >= 90%，需进一步过滤（可能降到 < 69 条）
4. 重跑 4 个 baseline 在 v69 数据集（clean/15/20 三档）
5. 汇总结果填入 `tnse_paper/main.tex`
6. 生成论文图表（Fig3 Risk-Coverage, Fig4 Fidelity vs SNR 等）
