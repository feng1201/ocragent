"""
build_subsets.py
----------------
Derives evaluation subsets from the test split, intended to support:
  - dense-semantic subset analysis
  - length-based analysis
  - noisy-channel robustness analysis

Subsets are saved to data/subsets/ as JSONL files.

Subset definitions
------------------
1. dense_semantic   — records with semantic_density_score >= 4.0 (if annotated)
                      OR top-30% by token_count/word_count ratio (fallback)
2. short_text       — test records with word_count <= 100
3. medium_text      — test records with 100 < word_count <= 300
4. long_text        — test records with word_count > 300
5. high_compression — records with token_count / word_count >= 1.5
                      (subword-heavy; harder to compress visually)
6. news_only        — source == "cnn_dailymail" (style_tag == "news")
7. academic_only    — source == "arxiv" (style_tag == "academic")
8. quality_passed   — records with quality_filter_pass == True (if annotated)
"""

import json
import logging
from pathlib import Path

import yaml
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).parent
BASE_DIR   = SCRIPT_DIR.parent
CFG_PATH   = BASE_DIR / "configs" / "builder_config.yaml"


def load_config() -> dict:
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)


def load_test_splits(splits_dir: Path) -> list[dict]:
    records = []
    for path in sorted(splits_dir.glob("*_test.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                records.append(json.loads(line))
    log.info("Loaded %d test records from %s", len(records), splits_dir)
    return records


def write_subset(records: list[dict], name: str, subsets_dir: Path) -> None:
    out = subsets_dir / f"{name}.jsonl"
    with open(out, "w", encoding="utf-8") as fout:
        for rec in records:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log.info("  subset %-25s  %d records → %s", name, len(records), out.name)


def build_subsets(records: list[dict], subsets_dir: Path) -> dict:
    subsets_dir.mkdir(parents=True, exist_ok=True)
    stats = {}

    # ── 1. Dense semantic ────────────────────────────────────────────────────
    annotated = [r for r in records if r.get("semantic_density_score") is not None]
    if annotated:
        dense = [r for r in annotated if r["semantic_density_score"] >= 4.0]
    else:
        # Fallback: top-30% by token_per_word ratio
        for r in records:
            wc = r.get("word_count", 1) or 1
            r["_tpw"] = r.get("token_count", wc) / wc
        threshold = sorted(r["_tpw"] for r in records)[int(0.7 * len(records))]
        dense = [r for r in records if r.get("_tpw", 0) >= threshold]
    write_subset(dense, "dense_semantic", subsets_dir)
    stats["dense_semantic"] = len(dense)

    # ── 2–4. Length-based ───────────────────────────────────────────────────
    short  = [r for r in records if r.get("word_count", 0) <= 100]
    medium = [r for r in records if 100 < r.get("word_count", 0) <= 300]
    long_  = [r for r in records if r.get("word_count", 0) > 300]
    for name, sub in [("short_text", short), ("medium_text", medium), ("long_text", long_)]:
        write_subset(sub, name, subsets_dir)
        stats[name] = len(sub)

    # ── 5. High compression pressure ───────────────────────────────────────
    high_comp = [
        r for r in records
        if r.get("word_count", 1) > 0
        and r.get("token_count", 0) / r.get("word_count", 1) >= 1.5
    ]
    write_subset(high_comp, "high_compression", subsets_dir)
    stats["high_compression"] = len(high_comp)

    # ── 6. News only ────────────────────────────────────────────────────────
    news = [r for r in records if r.get("source") == "dailymail"]
    write_subset(news, "news_only", subsets_dir)
    stats["news_only"] = len(news)

    # ── 7. Academic only ────────────────────────────────────────────────────
    academic = [r for r in records if r.get("source") == "arxiv"]
    write_subset(academic, "academic_only", subsets_dir)
    stats["academic_only"] = len(academic)

    # ── 8. Quality-passed ───────────────────────────────────────────────────
    quality_recs = [r for r in records if r.get("quality_filter_pass") is True]
    if quality_recs:
        write_subset(quality_recs, "quality_passed", subsets_dir)
        stats["quality_passed"] = len(quality_recs)
    else:
        log.info("  No quality annotation found; skipping quality_passed subset.")

    return stats


def main() -> None:
    cfg = load_config()
    splits_dir  = BASE_DIR / cfg["paths"]["splits"]
    subsets_dir = BASE_DIR / cfg["paths"]["subsets"]

    records = load_test_splits(splits_dir)
    if not records:
        log.error("No test records found. Run create_splits.py first.")
        return

    stats = build_subsets(records, subsets_dir)

    # Save subset stats
    report_path = BASE_DIR / cfg["paths"]["reports"] / "subset_statistics.json"
    with open(report_path, "w") as f:
        json.dump(stats, f, indent=2)

    log.info("Subset statistics saved to %s", report_path)
    log.info("build_subsets.py finished.")


if __name__ == "__main__":
    main()
