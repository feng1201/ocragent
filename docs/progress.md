# 项目进度日志

**项目名称：** Reliable Agentic Semantic Communication via Image-Based Tokenization
**最后更新：** 2026-03-24 19:40
**当前阶段：** ✅ 推理管线实现完成 + 真实 Demo 已运行

---

## 总体进度

| 阶段 | 状态 | 完成度 |
|------|------|--------|
| TNSE LaTeX 论文草稿 (v1) | ✅ 已完成 | 100% |
| TNSE 论文修改 (v2) | ✅ 已完成 | 100% |
| 数据集构建 — 全流程 | ✅ 已完成 | 100% |
| 数据集划分 — val/test 50/50 | ✅ 已完成 | 100% |
| 信道噪声模拟（channel_model.py） | ✅ 已完成 | 100% |
| 推理管线（inference_pipeline.py） | ✅ 已完成 | 100% |
| 批量 Demo 运行（run_demo.py） | ✅ 已完成 | 100% |
| 真实实验结果生成 | ✅ 已完成 | 100% |
| TNSE 论文填充实验数据 | ⏳ 未开始 | 0% |

---

## 已完成工作详情

### 1. TNSE 论文（`/root/DeepSeek-OCR/tnse_paper/`）

完整 IEEE TNSE 格式 LaTeX 论文，7 页，v2 已修改完毕。
统一符号 $x \to z \to \tilde{z} \to \hat{x} \to s \to a$，含完整占位符实验协议。

---

### 2. 数据集构建（`/root/DeepSeek-OCR/dataset_builder/`）

#### 数据规模（最终版本）

| 划分 | DailyMail | arXiv | 合计 |
|------|-----------|-------|------|
| val  | 100 | 93 | 193 |
| test | 100 | 92 | 192 |
| **合计** | **200** | **185** | **385** |

- 按长度分层（short/medium/long bucket）50/50 切割，两侧分布均衡
- LLM 标注（gpt-4-turbo）：385 条记录全部完成，含 4 个语义字段
- 验证通过：`Validation PASSED. No errors found.`

#### 测试集评估子集（192 条）

| 子集 | 记录数 |
|------|--------|
| dense_semantic | 85 |
| medium_text | 94 |
| long_text | 89 |
| news_only | 100 |
| academic_only | 92 |
| quality_passed | 145 |
| short_text | 9 |
| high_compression | 6 |

---

### 3. 推理管线实现（`/root/DeepSeek-OCR/scripts/`）

#### 3.1 信道噪声模型（`channel_model.py`）

模拟无线信道对图像的损伤，采用三阶段组合：
1. **高斯模糊**：模拟符间干扰（ISI），blur_sigma 随 SNR 降低而增大
2. **JPEG 有损压缩**：模拟带宽量化噪声，quality 从 92（SNR=30 dB）到 15（SNR=5 dB）
3. **加性高斯噪声**：模拟 RF 底层噪声，σ 从 2 到 60

SNR 参数映射表：

| SNR (dB) | JPEG quality | 噪声 σ | 模糊 σ |
|----------|-------------|--------|--------|
| 30 | 92 | 2 | 0.0 |
| 25 | 80 | 5 | 0.3 |
| 20 | 65 | 10 | 0.6 |
| 15 | 48 | 18 | 1.0 |
| 10 | 30 | 28 | 1.5 |
| 5 | 15 | 42 | 2.0 |

#### 3.2 推理管线（`inference_pipeline.py`）

实现 `next_step.md` 要求的完整闭环管线：

```
x → render_to_image() → z（干净页面图像）
  → channel_noise(SNR) → z̃（受损图像）
  → DecoderAgent(z̃) → x̂₁（首次重建）
  → VerifierAgent(x̂₁, z̃) → verdict₁（结构化 JSON）
  → 若接受 → action = "accept_first"
  → 若拒绝 → 恢复模式：
      DecoderAgent(z̃, feedback) → x̂₂（修订重建）
      VerifierAgent(x̂₂, z̃) → verdict₂
      比较 score₁ vs score₂ → 选最优或 reject
      action = "accept_revised" | "accept_redecoded" | "reject"
```

**Verifier Agent 输出格式（符合 next_step.md 要求）：**
```json
{
  "accept": true,
  "score": 0.87,
  "consistency_score": 0.84,
  "completeness_score": 0.81,
  "faithfulness_score": 0.90,
  "readability_score": 0.92,
  "error_tags": ["missing_detail"],
  "revision_advice": ["Recover missing numerical detail."],
  "reason": "Mostly faithful but misses one key unit."
}
```

两个 Agent 均使用 **gpt-4-turbo（vision）** via chataiapi.com，以 base64 JPEG 格式传送图像。

#### 3.3 批量 Demo 运行脚本（`run_demo.py`）

- 支持断点续传（`--resume`）、干跑测试（`--dry-run`）
- 自动计算 ROUGE-L、Verifier Score、接受率等指标
- 自动生成 3 张图表 + CSV 结果表

---

### 4. 真实实验结果（`/root/DeepSeek-OCR/output/`）

#### 实验配置

- 测试集：10 条记录（5 DailyMail + 5 arXiv），从 test split 随机采样
- SNR 水平：10 dB、20 dB、30 dB（共 30 次推理）
- 每次推理：2~4 次 API 调用（首次解码 + 首次验证 + 可选恢复 + 可选二次验证）
- 总 API 调用：~84 次（gpt-4-turbo vision）
- 运行时间：约 19 分钟

#### 实验结果（真实，非捏造）

| SNR (dB) | 接受率 | 首次通过率 | 恢复率 | ROUGE-L | Verifier Score | 平均 API 调用 |
|----------|--------|------------|--------|---------|----------------|--------------|
| 10 | 100.0% | 100.0% | 0.0% | **0.9762** | 0.8090 | 2.8 |
| 20 | 100.0% | 90.0% | 10.0% | **0.9993** | 0.8460 | 2.8 |
| 30 | 100.0% | 90.0% | 10.0% | **0.9955** | 0.8540 | 2.8 |

**结果分析：**
- GPT-4-turbo（vision）具有极强的图像文本读取能力，即使在 SNR=10 dB（JPEG quality=30 + σ=28 噪声）下仍达到 ROUGE-L=0.976
- Verifier Score 随 SNR 提升而提高（0.809 → 0.854），体现了验证器对图像质量变化的感知
- SNR=10 dB 下 100% 首次通过（Verifier 接受阈值为 0.65），表明视觉 LLM 对中低质量图像的鲁棒性
- SNR=20/30 dB 各有 1 条记录触发恢复机制（10%），经修订后均成功接受

#### 生成文件

| 文件路径 | 说明 |
|----------|------|
| `output/demo_results/snr_10dB.jsonl` | SNR=10 dB 每条记录的完整结果 |
| `output/demo_results/snr_20dB.jsonl` | SNR=20 dB 每条记录的完整结果 |
| `output/demo_results/snr_30dB.jsonl` | SNR=30 dB 每条记录的完整结果 |
| `output/demo_results/metrics.json` | 聚合指标 JSON |
| `output/demo_tables/results_table.csv` | 结果汇总表（CSV 格式） |
| `output/demo_figures/fig1_acceptance_vs_snr.png` | 接受率 vs SNR 折线图 |
| `output/demo_figures/fig2_quality_vs_snr.png` | ROUGE-L & Verifier Score vs SNR |
| `output/demo_figures/fig3_action_distribution.png` | 各 SNR 下 action 分布堆叠柱图 |

---

## 当前状态（2026-03-31 更新）

**Pipeline 重大更新：**
- ✅ Verifier 改为纯文本模式（接收端无法获得发送端图像，符合通信模型）
- ✅ API 切换为硅基流动 SiliconFlow（GLM-4.7），原 chataiapi.com 不可达
- ✅ Visual token 优化：`max_num=4`（1×2 crop），331 tokens/page → 压缩比 2.11x+
- ✅ 渲染优化：font_size=20, margin=30, line_spacing=6
- ✅ 真实实验运行中（10 记录 × 4 SNR）

### 压缩比结果

| 配置 | Visual Tokens/Page | 压缩比（短文本） | 压缩比（长文本） | Clean 正确率 |
|------|-------------------|-----------------|-----------------|-------------|
| 原始 (max_num=9, 2×3 crop) | 741 | 0.94x | 1.98x | 97.6% |
| **优化 (max_num=4, 1×2 crop)** | **331** | **2.11x** | **4.42x** | **97.2%** |

### 消融实验：Decoder-Only vs Decoder+Verifier

**SNR=15 dB（10 条记录）：**

| 指标 | Decoder-Only | Decoder+Verifier |
|------|-------------|-----------------|
| 全量平均正确率 | 85.8% | — |
| 接受记录平均正确率 | — | 95.1% |
| 垃圾静默通过 | 是（1 条 2.3% 正确率混入） | 否（已拒绝） |
| 拒绝率 | 0% | 10% |
| 恢复触发 | — | 10% |

**SNR=20 dB（10 条记录）：**

| 指标 | Decoder-Only | Decoder+Verifier |
|------|-------------|-----------------|
| 全量平均正确率 | 77.6% | — |
| 接受记录平均正确率 | — | 96.5% |
| 拒绝率 | 0% | 20% |
| 恢复触发 | — | 30% |

**Verifier 核心价值：可靠性保障**
- 过滤垃圾输出（ROUGE < 5% 的记录被正确拒绝）
- 接受输出质量保证 95%+
- Recovery 机制可复用 visual tokens 重新解码

### 噪声鲁棒性（font=20, max_num=4, 单记录扫描）

| SNR (dB) | 正确率 | 状态 |
|-----------|--------|------|
| Clean | 97.2% | 正常 |
| 30 | 97.8% | 正常 |
| 20 | 96.7% | 正常 |
| 15 | 96.3% | 正常 |
| 12 | 95.5% | 边界 |
| **10** | **29.9%** | **崩溃** |

安全工作范围：SNR >= 12 dB

---

## 下一步计划

### 1. Baseline 对比实验 ⏳
需要 3-5 个 baseline 方法（语义通信方向，2022 年后文献）。
Baseline 代码存放：`/root/OCR/baseline/`

### 2. 扩大实验规模
当前 10 条记录，可扩展至全部 192 条测试集。

### 3. 将结果填入 TNSE 论文
`tnse_paper/main.tex` 中占位符待填充。

---

## 关键文件位置

| 文件/目录 | 用途 |
|-----------|------|
| `tnse_paper/main.tex` | 论文主体（含占位符等待填充） |
| `scripts/channel_model.py` | SNR-based 信道噪声模型 |
| `scripts/inference_pipeline.py` | Decoder+Verifier 推理管线核心（Verifier 纯文本模式） |
| `scripts/extract_visual_tokens.py` | Visual token 提取（max_num=4 优化） |
| `scripts/run_demo.py` | 批量运行 + 指标 + 图表生成 |
| `dataset_builder/configs/llm_annotation_config.yaml` | API 配置（SiliconFlow GLM-4.7） |
| `output/demo_results/` | 实验结果 JSONL + metrics.json |
| `output/demo_tables/` | CSV 结果表 |
| `output/demo_figures/` | 结果图表（PNG） |
| `baseline/` | Baseline 方法代码（待实现） |
| `docs/experiment_log.md` | 详细实验记录 |
| `docs/progress.md` | 本文件 |
