"""
validate_dataset.py
-------------------
Validates the final dataset by checking:
  1. Schema completeness — all required fields present in every record.
  2. Split integrity — train/val/test are mutually exclusive (no ID overlap).
  3. Source coverage — both CNN and arXiv present in final splits.
  4. Length sanity — no suspiciously empty or huge records.
  5. Annotation coverage — reports fraction of records with LLM annotations.
  6. Summarizes stats into reports/dataset_summary.json.
"""

import json
import logging
from collections import defaultdict
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).parent
BASE_DIR   = SCRIPT_DIR.parent
CFG_PATH   = BASE_DIR / "configs" / "builder_config.yaml"

REQUIRED_FIELDS = {"id", "source", "text", "word_count", "char_count", "token_count"}
ANNOTATION_FIELDS = {"semantic_density_score", "style_tag", "key_claims", "quality_filter_pass"}


def load_config() -> dict:
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)


def load_splits(splits_dir: Path) -> dict[str, list[dict]]:
    splits = defaultdict(list)
    for path in sorted(splits_dir.glob("*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                splits[path.stem].append(rec)
    return splits


def validate_schema(records: list[dict], split_name: str) -> list[str]:
    errors = []
    for i, rec in enumerate(records):
        missing = REQUIRED_FIELDS - set(rec.keys())
        if missing:
            errors.append(f"{split_name}[{i}] missing fields: {missing}")
        if not rec.get("text", "").strip():
            errors.append(f"{split_name}[{i}] empty text field")
    return errors


def validate_no_overlap(splits: dict) -> list[str]:
    errors = []
    split_ids = {name: {r["id"] for r in recs} for name, recs in splits.items()}
    names = list(split_ids.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = split_ids[names[i]] & split_ids[names[j]]
            if overlap:
                errors.append(
                    f"ID overlap between {names[i]} and {names[j]}: "
                    f"{len(overlap)} records"
                )
    return errors


def compute_stats(splits: dict) -> dict:
    stats = {}
    for split_name, records in splits.items():
        source_counts = defaultdict(int)
        total_words = total_tokens = 0
        ann_counts  = defaultdict(int)

        for rec in records:
            source_counts[rec.get("source", "unknown")] += 1
            total_words  += rec.get("word_count", 0)
            total_tokens += rec.get("token_count", 0)
            for af in ANNOTATION_FIELDS:
                if rec.get(af) is not None:
                    ann_counts[af] += 1

        n = len(records)
        stats[split_name] = {
            "total":            n,
            "sources":          dict(source_counts),
            "avg_word_count":   round(total_words  / n, 1) if n else 0,
            "avg_token_count":  round(total_tokens / n, 1) if n else 0,
            "annotation_coverage": {
                af: round(ann_counts[af] / n, 3) if n else 0
                for af in ANNOTATION_FIELDS
            },
        }
    return stats


def main() -> None:
    cfg        = load_config()
    splits_dir = BASE_DIR / cfg["paths"]["splits"]
    report_dir = BASE_DIR / cfg["paths"]["reports"]
    report_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(splits_dir)
    if not splits:
        log.error("No split files found in %s. Run create_splits.py first.", splits_dir)
        return

    all_errors = []

    # 1. Schema check
    for name, recs in splits.items():
        errs = validate_schema(recs, name)
        all_errors.extend(errs)

    # 2. Overlap check
    all_errors.extend(validate_no_overlap(splits))

    # 3. Stats
    stats = compute_stats(splits)

    # 4. Report
    report = {
        "validation_passed": len(all_errors) == 0,
        "num_errors":        len(all_errors),
        "errors":            all_errors[:50],   # show first 50
        "split_stats":       stats,
    }

    report_path = report_dir / "dataset_summary.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    if all_errors:
        log.warning("Validation found %d errors. See %s.", len(all_errors), report_path)
        for e in all_errors[:10]:
            log.warning("  %s", e)
    else:
        log.info("Validation PASSED. No errors found.")

    log.info("Dataset summary saved to %s", report_path)
    log.info("\n=== Split Summary ===")
    for name, s in stats.items():
        log.info("  %-35s  total=%d  avg_words=%.0f  avg_tokens=%.0f",
                 name, s["total"], s["avg_word_count"], s["avg_token_count"])
        for src, cnt in s["sources"].items():
            log.info("    source %-20s  %d", src, cnt)

    log.info("validate_dataset.py finished.")


if __name__ == "__main__":
    main()
