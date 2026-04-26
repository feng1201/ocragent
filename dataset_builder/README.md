# Dataset Builder — SemCom Benchmark v1

Reproducible dataset pipeline for the paper:
**Reliable Agentic Semantic Communication via Image-Based Tokenization
and Multi-Agent Verification for 6G Intelligent Networks**

---

## Datasets

| Dataset | Source | API Cost | Download Method |
|---------|--------|----------|-----------------|
| CNN/DailyMail | HuggingFace Hub | **Free** | `datasets` library |
| arXiv abstracts | arXiv public API | **Free** | `arxiv` Python package |

Neither dataset requires a paid API key.

---

## Quick Start

```bash
cd dataset_builder

# 1. Download raw data (~5–15 min depending on network)
python scripts/fetch_data.py

# 2. Normalize to unified schema
python scripts/normalize_data.py

# 3. Filter & deduplicate
python scripts/clean_data.py

# 4. LLM annotation (optional but recommended; uses API credits)
python scripts/annotate_llm.py

# 5. Create train/val/test splits
python scripts/create_splits.py

# 6. Build evaluation subsets
python scripts/build_subsets.py

# 7. Validate and generate summary report
python scripts/validate_dataset.py
```

---

## Configuration

| File | Purpose |
|------|---------|
| `configs/builder_config.yaml` | Data sources, paths, filter settings |
| `configs/llm_annotation_config.yaml` | LLM API key, model, tasks, rate limits |
| `configs/split_config.yaml` | Split ratios, size caps, seed |

---

## Unified Record Schema

```json
{
  "id":                "cnn-train-000001",
  "source":            "cnn_dailymail",
  "hf_split":          "train",
  "text":              "Full article or abstract text...",
  "reference_summary": "Gold summary or title...",
  "word_count":        312,
  "char_count":        1820,
  "token_count":       398,
  "metadata":          { "original_id": "...", "url": "..." },
  "split":             "train",

  "semantic_density_score": 3.8,
  "style_tag":              "news",
  "key_claims":             ["Claim 1", "Claim 2"],
  "quality_filter_pass":    true
}
```

---

## Evaluation Subsets (data/subsets/)

| Subset | Definition |
|--------|------------|
| `dense_semantic` | density_score ≥ 4.0 (or top-30% token/word ratio) |
| `short_text` | word_count ≤ 100 |
| `medium_text` | 100 < word_count ≤ 300 |
| `long_text` | word_count > 300 |
| `high_compression` | token/word ratio ≥ 1.5 |
| `news_only` | source == cnn_dailymail |
| `academic_only` | source == arxiv |
| `quality_passed` | quality_filter_pass == true |

---

## LLM Annotation Prompts (prompts/)

| Prompt | Output field | Description |
|--------|-------------|-------------|
| `density_prompt.txt` | `semantic_density_score` | 1–5 float |
| `style_prompt.txt` | `style_tag` | news / academic / narrative |
| `key_claims_prompt.txt` | `key_claims` | list of ≤5 key facts |
| `quality_filter_prompt.txt` | `quality_filter_pass` | bool |

---

## Reports (reports/)

- `dataset_summary.json` — validation results + per-split statistics
- `split_statistics.json` — record counts per split
- `subset_statistics.json` — subset sizes
- `annotation_quality_report.json` — annotation coverage (if run)
