# 项目全局上下文文档

> **用途：** 供新对话框快速恢复上下文，无需重读代码。
> **最后更新：** 2026-03-25
> **状态：** 正确架构已实现并验证（DeepSeek-OCR Decoder + GPT-4-turbo Verifier），小规模实验完成。

---

## 一、项目概述

**论文题目：** Reliable Agentic Semantic Communication via Image-Based Tokenization and Multi-Agent Verification for 6G Networks

**核心思想：**
将文本转换为页面图像（image-based tokenization），用 DeepSeek-OCR 本地模型提取视觉 token 作为"语义 token"在信道传输；接收端 DeepSeek-OCR LLM 根据含噪图像重建原文（Decoder Agent）；GPT-4-turbo 对重建结果打分并提供反馈（Verifier Agent），形成闭环可靠性控制。

**目标期刊：** IEEE Transactions on Network Science and Engineering (TNSE)

**关键符号链：**
```
x → render → z (清晰页面图) → channel_noise(SNR) → z̃ (含噪图)
  → DeepSeek-OCR (SAM+CLIP encode → LLM decode) → x̂₁
  → GPT-4-turbo Verifier(x̂₁, z̃) → verdict₁ {accept, score, error_tags, revision_advice}
  → [若拒绝] → DeepSeek-OCR (recovery prompt + 复用视觉token) → x̂₂
  → GPT-4-turbo Verifier(x̂₂, z̃) → verdict₂
  → 选最优 → 最终动作
```

- `x`：原始文本
- `z`：渲染后清晰页面图像（PDF→PNG，A4 排版）
- `z̃`：经信道扰动后的含噪接收图像
- `x̂₁`：DeepSeek-OCR 首次解码文本（decoder-only 基线）
- `x̂₂`：根据 Verifier 反馈进行恢复解码的文本
- `decoded_final`：最终输出（可能为 x̂₁ 或 x̂₂）

**最终动作标签：** `accept_first` / `accept_revised` / `reject`

**关键设计决策（架构层面）：**
- Decoder = **DeepSeek-OCR 本地模型**（SAM + CLIP 视觉编码器 + LLM 解码器）
- Verifier = **GPT-4-turbo API**（仅用于评估，不参与解码）
- 视觉 token（SAM+CLIP 特征）在初次解码后**缓存在 CPU**，Recovery 阶段复用，只重新 tokenize 文字提示——避免重复运行昂贵的视觉编码器

---

## 二、目录结构

```
/root/DeepSeek-OCR/
├── tnse_paper/                   ← IEEE TNSE 论文 LaTeX 源文件
│   ├── main.tex                  ← 完整论文（7页，v2已修改，含占位符）
│   ├── IEEEtran.cls / .bst       ← IEEE 格式
│   ├── references.bib            ← 30+ 参考文献
│   ├── METHOD.pdf                ← 系统框架图
│   └── new_loss.png              ← 损失分布图
│
├── dataset_builder/              ← 数据集构建管线（全部完成）
│   ├── configs/
│   │   ├── builder_config.yaml
│   │   ├── llm_annotation_config.yaml  ← API密钥、model、rate_limit 在此
│   │   └── split_config.yaml          ← val/test 50/50 划分配置
│   ├── scripts/
│   │   ├── fetch_data.py         ← 抓取数据
│   │   ├── normalize_data.py     ← 统一 schema
│   │   ├── clean_data.py         ← 去重+过滤
│   │   ├── annotate_llm.py       ← LLM语义标注（可断点续传）
│   │   ├── create_splits.py      ← val/test 分层切割（按 length bucket）
│   │   ├── build_subsets.py      ← 生成8个评估子集
│   │   └── validate_dataset.py   ← 验证
│   ├── data/
│   │   ├── splits/               ← dailymail_val/test.jsonl, arxiv_val/test.jsonl
│   │   └── subsets/              ← 8个评估子集.jsonl
│   └── prompts/                  ← 4个LLM标注任务的 prompt 模板
│
├── scripts/                      ← 推理管线核心脚本
│   ├── channel_model.py          ← SNR→JPEG+高斯噪声+模糊的信道模拟
│   ├── inference_pipeline.py     ← Decoder+Verifier 闭环管线（核心）
│   ├── run_demo.py               ← 批量运行+指标+图表生成
│   ├── text_to_image.py          ← 文本→PDF→分页PNG 渲染
│   ├── extract_visual_tokens.py  ← DeepSeek-OCR 视觉 token 提取工具
│   ├── run_visual_tokens.py      ← 从已保存 token 做推理工具
│   ├── story_semantic_eval.py    ← 端到端评测脚本（文档→OCR→统计）
│   ├── runtime_utils.py          ← torch 运行时工具（cuDNN fallback）
│   └── watch_file_and_run.py     ← 文件监听自动运行工具
│
├── DeepSeek-OCR/                 ← 本地模型目录 ✅ 权重已完整
│   ├── modeling_deepseekocr.py
│   ├── modeling_deepseekv2.py
│   ├── deepencoder.py
│   ├── conversation.py
│   ├── config.json
│   ├── tokenizer.json / tokenizer_config.json
│   ├── model.safetensors.index.json
│   └── model-00001-of-000001.safetensors  ← ✅ 权重文件已存在（约6.5GB）
│
├── output/
│   ├── demo_results/
│   │   ├── snr_10dB.jsonl / snr_20dB.jsonl / snr_30dB.jsonl
│   │   └── metrics.json          ← 最新聚合指标
│   ├── demo_tables/results_table.csv
│   └── demo_figures/
│       ├── fig1_acceptance_vs_snr.png
│       ├── fig2_ablation_rouge_vs_snr.png   ← decoder-only vs +verifier 消融图
│       └── fig3_action_distribution.png
│
├── docs/
│   ├── PROJECT_CONTEXT.md        ← 本文件
│   ├── progress.md               ← 详细进度日志（中文）
│   └── next_step.md              ← 历史任务说明（已全部完成）
├── readme_ocr_v2.md              ← V2 使用说明（DeepSeek-OCR 正确流程）
├── wiriting_method_v2.md         ← 论文写作要求（当前版本依据）
└── dataset_get.md                ← 数据集构建需求说明
```

---

## 三、已完成工作

### 阶段 1：TNSE 论文撰写 ✅

| 版本 | 内容 |
|------|------|
| v1 | 将硕士中期报告转为 IEEE TNSE 格式，7页，成功编译 |
| v2 | 按 `wiriting_method_v2.md` 修改：删除 MSE 时间序列表，统一符号体系，实验部分替换为占位符协议 |

**论文结构（v2）：**
1. Introduction — 6G 语义通信动机，3个贡献
2. Related Work — 语义通信/目标导向通信/选择性预测/LLM智能体
3. System Model — $x \to z \to \tilde{z} \to \hat{x} \to s \to a$ 符号体系
4. Method — 图像化分词 + Decoder Agent + Verifier Agent + 拒绝控制
5. Experimental Protocol — A/B/C/D 4组基线，5个图表占位符，3个表格占位符
6. Discussion / Conclusion

**编译命令：**
```bash
cd /root/DeepSeek-OCR/tnse_paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

### 阶段 2：数据集构建 ✅

**最终规模：**

| 划分 | DailyMail | arXiv | 合计 |
|------|-----------|-------|------|
| val  | 100 | 93 | 193 |
| test | 100 | 92 | 192 |
| 合计 | 200 | 185 | 385 |

- val/test 50/50 按 length bucket（short/medium/long）分层采样
- LLM 标注（gpt-4-turbo）：semantic_density_score / style_tag / key_claims / quality_filter_pass
- 8 个评估子集来自 test split（192条）

---

### 阶段 3：推理管线实现 ✅（架构已修正）

#### 3.1 信道噪声模型（`scripts/channel_model.py`）

三阶段组合噪声，SNR 参数映射：

| SNR (dB) | JPEG quality | σ_noise | σ_blur |
|----------|-------------|---------|--------|
| 30 | 92 | 2 | 0.0 |
| 25 | 80 | 5 | 0.3 |
| 20 | 65 | 10 | 0.6 |
| 15 | 48 | 18 | 1.0 |
| 10 | 30 | 28 | 1.5 |
| 5  | 15 | 42 | 2.0 |

#### 3.2 推理管线（`scripts/inference_pipeline.py`）

**正确架构（2026-03-25 修正）：**
- Decoder Agent = **DeepSeek-OCR 本地模型**
- Verifier Agent = **GPT-4-turbo API**（仅用于评估）

```python
from scripts.inference_pipeline import DeepSeekDecoder, load_decoder, run_inference

# 加载本地模型（只需一次）
decoder = load_decoder({
    "model_path": "/root/DeepSeek-OCR/DeepSeek-OCR",
    "base_size": 640,
    "image_size": 640,
    "crop_mode": True,
    "max_new_tokens": 1024,
})

# 单条推理
result = run_inference(
    record=record,
    snr_db=20,
    decoder=decoder,            # DeepSeek-OCR
    verifier_client=openai_client,  # GPT-4-turbo（Verifier only）
    cfg=pipeline_cfg,
)
```

**管线内部流程：**
1. `render_text_to_image(text)` → 多页 PNG（A4，200 DPI，justify 对齐）
2. `apply_channel_noise(img, snr_db)` → 含噪图像 z̃
3. `evt.prepare_inputs()` + `evt.compute_visual_tokens()` → 视觉 token（**缓存 CPU**）
4. `model.generate()` → x̂₁（初次解码）
5. `verifier_agent(openai, gpt-4-turbo, z̃_page1, x̂₁)` → verdict₁ (+1 API call)
6. 若 score ≥ 0.65 且 accept=True → `accept_first`，结束
7. 否则 → 用 verdict₁ 的 error_tags + revision_advice 构建 recovery prompt
8. 复用缓存视觉 token，重新 tokenize recovery prompt → 再次 `model.generate()` → x̂₂
9. `verifier_agent(openai, gpt-4-turbo, z̃_page1, x̂₂)` → verdict₂ (+1 API call)
10. score₂ > score₁ → `accept_revised`（取 x̂₂）；否则 → 保留 x̂₁；两次均 < 0.40 → `reject`

**返回字段：**
```python
{
    "record_id": "dm-000111",
    "source": "dailymail",
    "original_text": "...",     # 原文（用于计算 ROUGE）
    "snr_db": 20.0,
    "channel_params": {"jpeg_quality": 65, "noise_sigma": 10, "blur_sigma": 0.6},
    "action": "accept_first",   # accept_first / accept_revised / reject
    "decoded_1": "...",         # DeepSeek-OCR 原始输出（decoder-only 基线，用于消融）
    "decoded_final": "...",     # 最终输出（经 Verifier 润色后）
    "scores_1": {...},          # Verifier 第一次打分 JSON
    "scores_2": None or {...},  # Verifier 第二次打分（触发恢复时才有）
    "n_api_calls": 1,           # 本次消耗 Verifier API 调用次数（1 or 2）
    "render_tokens": 741,       # 视觉 token 数量（SAM+CLIP 提取）
}
```

**Verifier 输出格式：**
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

**关键阈值：**
- `accept_threshold = 0.65`：score ≥ 0.65 且 accept=True → 一次通过
- `reject_threshold = 0.40`：两次均 < 0.40 → 拒绝

#### 3.3 批量运行脚本（`scripts/run_demo.py`）

```bash
# 标准运行（DeepSeek-OCR 模型自动加载）
python scripts/run_demo.py --n-records 10 --snr-levels 10 20 30

# 指定自定义模型路径
python scripts/run_demo.py --model-path /root/DeepSeek-OCR/DeepSeek-OCR --n-records 10

# 断点续传
python scripts/run_demo.py --n-records 10 --resume

# dry-run（不加载模型，不调用 API，测试逻辑）
python scripts/run_demo.py --n-records 4 --dry-run
```

---

### 阶段 4：真实实验结果 ✅（使用正确架构）

**实验配置（2026-03-25 运行）：**
- 测试集：4 条记录（2 DailyMail + 2 arXiv），从 test split 随机采样
- SNR：10 / 20 / 30 dB（共 12 次推理）
- Decoder：DeepSeek-OCR 本地模型（`model-00001-of-000001.safetensors`，约 6.5GB，bfloat16）
- Verifier：gpt-4-turbo via chataiapi.com
- 运行时间：约 30 分钟（含模型冷启动约 13 分钟）

**实验结果（最新，正确架构）：**

| SNR (dB) | 接受率 | 首次通过率 | 恢复率 | ROUGE-L (decoder) | ROUGE-L (+verifier) | Verifier Score | Avg API calls |
|----------|--------|------------|--------|-------------------|---------------------|----------------|---------------|
| 10 | 100% | 75% | 25% | 0.9482 | 0.9482 | 0.765 | 1.5 |
| 20 | 100% | 75% | 25% | 0.9901 | 0.9901 | 0.775 | 1.5 |
| 30 | 100% | 75% | 25% | 0.9889 | 0.9889 | 0.778 | 1.5 |

**结果解读：**
1. **DeepSeek-OCR 解码质量高**：ROUGE-L 达 0.948~0.990，即使在 SNR=10 dB（重度噪声）下也保持良好重建效果
2. **恢复机制有效触发**：25% 记录（各 SNR 均 1 条）触发了恢复，经两次解码后均成功接受
3. **ROUGE Δ = 0.0**：两次解码结果 ROUGE 相同，说明 DeepSeek-OCR 输出稳定，Verifier 在本实验规模下的润色增益不显著——需要更大样本量或更难场景（低 SNR）才能体现
4. **平均 API 调用 = 1.5**（每条记录只调用 Verifier 1~2 次，DeepSeek-OCR 本地运行不计入）

**与历史结果对比（架构修正前）：**

| 对比项 | 旧版（GPT-4 作 Decoder） | 新版（DeepSeek-OCR 作 Decoder） |
|--------|--------------------------|----------------------------------|
| Decoder | GPT-4-turbo API | DeepSeek-OCR 本地模型 ✅ |
| ROUGE-L | 0.976~0.999 | 0.948~0.990 |
| 成本 | 高（Decoder+Verifier 共4次API） | 低（只有 Verifier 调 API） |
| 论文正确性 | ❌ 不符合系统设计 | ✅ 符合论文描述 |

---

## 四、LLM API 配置（Verifier Agent 专用）

```yaml
# 文件：/root/DeepSeek-OCR/dataset_builder/configs/llm_annotation_config.yaml
llm:
  api_key: "sk-AOdCubSMuY99OYFyI1Y7gsgb4BYhuhaHJ32PHHW1VQbHPMlF"
  base_url: "https://api.chataiapi.com/v1"
  model: "gpt-4-turbo"           # 支持 vision（base64 JPEG 图像输入）
  temperature: 0.0
rate_limit:
  requests_per_minute: 20
  retry_attempts: 3
  retry_delay: 5
```

此 API 兼容 OpenAI SDK，gpt-4-turbo 支持 vision 输入。

---

## 五、DeepSeek-OCR 本地模型状态 ✅

```
/root/DeepSeek-OCR/DeepSeek-OCR/
├── modeling_deepseekocr.py   ✅
├── modeling_deepseekv2.py    ✅
├── deepencoder.py            ✅
├── conversation.py           ✅
├── config.json               ✅
├── tokenizer.json            ✅
├── model.safetensors.index.json  ✅
└── model-00001-of-000001.safetensors  ✅（约 6.5GB，已完整下载）
```

**模型架构：**
- SAM 视觉编码器（局部特征，处理裁剪子图）
- CLIP 视觉编码器（全局特征，处理缩放全图）
- 投影层（Projector）将视觉特征映射到 LLM 输入空间
- DeepSeek-V2 LLM 解码器

**已知限制：**
- 输出有时包含 `<|ref|>...<|/ref|>` 检测标签，已在 pipeline 中自动清理（`_clean_ocr_output()`）
- 偶有重复句子，已通过 `no_repeat_ngram_size=6` 缓解
- 模型加载耗时约 2-5 分钟（首次冷启动，后续复用同一实例）

---

## 六、待完成工作

### 优先级 1：将真实结果填入 TNSE 论文

文件：`/root/DeepSeek-OCR/tnse_paper/main.tex`

当前论文实验部分有以下占位符待填充：

| 占位符 | 对应已有数据 |
|--------|-------------|
| Table 1（系统性能对比） | SNR=10/20/30 dB 的 ROUGE-L + 接受率 |
| Table 2（消融研究） | decoder_only vs +verifier（当前 Δ≈0，需更多记录） |
| Table 3（子集分析） | 需在 dense_semantic / news_only / academic_only 子集上运行 |
| Figure 3（Risk-Coverage 曲线） | 以拒绝阈值变化绘制 Coverage vs (1-ROUGE) |
| Figure 4（Fidelity vs SNR） | 已有 fig2_ablation_rouge_vs_snr.png，可直接使用 |

### 优先级 2：扩大实验规模（推荐）

目前只有 4 条记录，样本量太小，建议扩至更多：

```bash
# 20 条记录 × 6 SNR = 120 次推理（约 60-90 分钟）
python scripts/run_demo.py --n-records 20 --snr-levels 5 10 15 20 25 30 --resume

# 全量测试集 × 6 SNR（约 3-5 小时）
python scripts/run_demo.py --n-records 96 --snr-levels 5 10 15 20 25 30 --resume
```

扩大样本后，低 SNR（5 dB）条件下 Verifier 的润色效果预计更明显。

### 优先级 3：消融实验设计

| 组别 | 配置 | 说明 |
|------|------|------|
| Group A（基线） | `accept_threshold=1.1`（永不接受，直接输出） | 纯 Decoder，无 Verifier |
| Group B（无恢复） | `reject_threshold=1.1`（永不恢复，只评分） | Verifier 打分但不触发 recovery |
| Group C（完整系统） | 当前默认配置 | Decoder + Verifier + Recovery |

---

## 七、运行环境

```
Python 3.12
CUDA 可用（RTX 系列）
torch 2.6.0（bfloat16 推理）
transformers
openai >= 1.0
rouge-score
matplotlib
Pillow
numpy
PyMuPDF (fitz)
```

**重要注意事项：**
- 所有脚本必须从 `/root/DeepSeek-OCR/` 根目录运行（相对 import）
- DeepSeek-OCR 模型只需加载一次，在 `run_demo.py` 主循环外调用 `load_decoder()`
- cuDNN SDPA 不稳定问题已通过 `runtime_utils.configure_torch_runtime()` 处理

---

## 八、快速恢复命令

```bash
cd /root/DeepSeek-OCR

# 查看最新实验结果
cat output/demo_results/metrics.json

# 查看各条记录详情（SNR=10dB）
cat output/demo_results/snr_10dB.jsonl | python -m json.tool | head -60

# 继续运行更多实验（断点续传）
python scripts/run_demo.py --n-records 20 --snr-levels 5 10 15 20 25 30 --resume

# dry-run 验证脚本正常（不加载模型）
python scripts/run_demo.py --n-records 4 --dry-run

# 编译论文
cd tnse_paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
