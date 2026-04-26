"""
create_splits.py
----------------
Creates deterministic val / test splits (no training phase).

Splitting strategy:
  - Records are stratified by word_count bucket (short / medium / long)
    within each source before splitting, so each bucket is equally
    represented in val and test.
  - Within each stratum the order is shuffled with a fixed seed.
  - Final ratio: val = 50 %, test = 50 % (configurable in split_config.yaml).

If annotated files exist, they are used; otherwise falls back to
the normalized files.
"""

import json
import logging
import random
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).parent
BASE_DIR   = SCRIPT_DIR.parent
CFG_PATH   = BASE_DIR / "configs" / "builder_config.yaml"
SPL_CFG    = BASE_DIR / "configs" / "split_config.yaml"


def load_configs() -> tuple[dict, dict]:
    with open(CFG_PATH) as f: cfg     = yaml.safe_load(f)
    with open(SPL_CFG)  as f: spl_cfg = yaml.safe_load(f)
    return cfg, spl_cfg


def best_source_file(cfg: dict, source_name: str) -> Path:
    ann_path  = BASE_DIR / cfg["paths"]["annotated"]  / f"{source_name}.jsonl"
    norm_path = BASE_DIR / cfg["paths"]["normalized"] / f"{source_name}.jsonl"
    if ann_path.exists():
        log.info("Using annotated file for %s.", source_name)
        return ann_path
    log.info("Annotated file not found for %s; using normalized.", source_name)
    return norm_path


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def length_bucket(record: dict) -> str:
    wc = record.get("word_count", 0)
    if wc <= 100:
        return "short"
    if wc <= 300:
        return "medium"
    return "long"


def stratified_val_test(records: list[dict], val_ratio: float,
                         rng: random.Random) -> tuple[list[dict], list[dict]]:
    """
    Split records into val / test using stratified sampling by length bucket.
    Returns (val_records, test_records).
    """
    # Group by length bucket
    buckets: dict[str, list[dict]] = {}
    for r in records:
        b = length_bucket(r)
        buckets.setdefault(b, []).append(r)

    val_all, test_all = [], []
    for bucket_name, recs in sorted(buckets.items()):
        recs = list(recs)
        rng.shuffle(recs)
        n_val = max(1, round(len(recs) * val_ratio))
        val_all.extend(recs[:n_val])
        test_all.extend(recs[n_val:])
        log.info("    bucket %-8s  total=%d  val=%d  test=%d",
                 bucket_name, len(recs), n_val, len(recs) - n_val)

    return val_all, test_all


def write_split(records: list[dict], split_name: str, source: str,
                splits_dir: Path) -> int:
    out = splits_dir / f"{source}_{split_name}.jsonl"
    with open(out, "w", encoding="utf-8") as fout:
        for rec in records:
            rec = dict(rec)
            rec["split"] = split_name
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log.info("  %s → %d records", out.name, len(records))
    return len(records)


def split_source(source_name: str, cfg: dict, spl_cfg: dict,
                 splits_dir: Path, rng: random.Random) -> dict:
    src_file = best_source_file(cfg, source_name)
    if not src_file.exists():
        log.warning("Source file missing for '%s', skipping.", source_name)
        return {}

    records  = load_jsonl(src_file)
    ratios   = spl_cfg["split"]
    val_ratio = ratios["val"]          # e.g. 0.50

    log.info("Splitting %s (%d records, val=%.0f%% / test=%.0f%%):",
             source_name, len(records),
             val_ratio * 100, (1 - val_ratio) * 100)

    val_recs, test_recs = stratified_val_test(records, val_ratio, rng)

    # Apply max-size caps
    max_val  = ratios.get("max_val")
    max_test = ratios.get("max_test")
    if max_val:  val_recs  = val_recs[:max_val]
    if max_test: test_recs = test_recs[:max_test]

    stats = {}
    stats[f"{source_name}_val"]  = write_split(val_recs,  "val",  source_name, splits_dir)
    stats[f"{source_name}_test"] = write_split(test_recs, "test", source_name, splits_dir)
    return stats


def main() -> None:
    cfg, spl_cfg = load_configs()
    seed = spl_cfg["split"].get("seed", cfg["project"]["seed"])
    rng  = random.Random(seed)

    splits_dir = BASE_DIR / cfg["paths"]["splits"]
    splits_dir.mkdir(parents=True, exist_ok=True)

    # Remove any old train split files that may exist from a previous run
    for old in splits_dir.glob("*_train.jsonl"):
        old.unlink()
        log.info("Removed old train split file: %s", old.name)

    stats = {}
    for source_name in ("dailymail", "arxiv"):
        stats.update(split_source(source_name, cfg, spl_cfg, splits_dir, rng))

    report_path = BASE_DIR / cfg["paths"]["reports"] / "split_statistics.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(stats, f, indent=2)

    log.info("Split statistics saved to %s", report_path)
    log.info("create_splits.py finished.")
    for k, v in stats.items():
        log.info("  %-30s  %d records", k, v)


if __name__ == "__main__":
    main()
