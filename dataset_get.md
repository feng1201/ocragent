# Dataset Builder Design Document
## Project: Reliable Agentic Semantic Communication via Image-Based Tokenization and Multi-Agent Verification

---

## 1. Objective

Build a reproducible `dataset_builder` pipeline for two datasets:

1. **CNN/DailyMail**
2. **arXiv abstracts**

The output of this pipeline will be a **static experimental benchmark snapshot** for semantic communication research, with support for:

- semantic reconstruction experiments,
- communication-budget analysis,
- reliability / rejection-aware evaluation,
- later expansion toward agentic semantic communication tasks.

The builder must produce:
- raw data snapshots,
- normalized unified records,
- optional LLM-assisted annotations,
- fixed train/val/test splits,
- derived evaluation subsets.

The pipeline must be deterministic and versioned.

---

## 2. High-Level Design Principles

### 2.1 Reproducibility first
Do not rely on live data access during every experiment run.
The builder should create local static snapshots.

### 2.2 Preserve raw data
Never overwrite the original raw fields.
All cleaning and annotation must happen in downstream layers.

### 2.3 Unified schema
Both datasets must be converted into a shared canonical format.

### 2.4 LLM as assistant, not oracle
LLMs may be used for:
- filtering assistance,
- lightweight metadata annotation,
- semantic structure extraction.

LLMs must **not**:
- rewrite the gold text,
- replace the reference text,
- generate synthetic ground truth.

### 2.5 Experimental usefulness
The final benchmark should support:
- main baseline experiments,
- ablation studies,
- length-based analysis,
- dense-semantic subset analysis,
- noisy-channel robustness analysis.

---

## 3. Target Directory Structure

Use the following project structure:

```text
dataset_builder/
├── configs/
│   ├── builder_config.yaml
│   ├── llm_annotation_config.yaml
│   └── split_config.yaml
├── data/
│   ├── raw/
│   │   ├── cnn_dailymail/
│   │   └── arxiv_abstracts/
│   ├── normalized/
│   ├── annotated/
│   ├── splits/
│   └── subsets/
├── prompts/
│   ├── density_prompt.txt
│   ├── style_prompt.txt
│   ├── key_claims_prompt.txt
│   └── quality_filter_prompt.txt
├── scripts/
│   ├── fetch_data.py
│   ├── normalize_data.py
│   ├── clean_data.py
│   ├── annotate_llm.py
│   ├── create_splits.py
│   ├── build_subsets.py
│   └── validate_dataset.py
├── logs/
├── reports/
│   ├── dataset_summary.json
│   ├── split_statistics.json
│   └── annotation_quality_report.json
└── README.md

LLM api:
sk-AOdCubSMuY99OYFyI1Y7gsgb4BYhuhaHJ32PHHW1VQbHPMlF
base_url: https://api.chataiapi.com/v1
model: gpt-4-turbo