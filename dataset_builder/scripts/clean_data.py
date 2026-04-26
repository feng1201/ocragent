"""
clean_data.py
-------------
Applies length filtering and deduplication to normalized JSONL files.
Overwrites the normalized files in-place (originals are backed up).

Cleaning steps:
  1. Remove records below min_word_count or above max_word_count.
  2. Remove exact-duplicate texts (by SHA-256 hash of the text field).
  3. Write cleaned records back to data/normalized/ (backup kept as .bak).
"""

import hashlib
import json
import logging
import shutil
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


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clean_file(path: Path, min_words: int, max_words: int) -> dict:
    """Clean a single JSONL file. Returns stats dict."""
    # Backup original
    bak = path.with_suffix(".jsonl.bak")
    shutil.copy2(path, bak)

    records   = []
    seen_hash = set()

    n_total = n_short = n_long = n_dup = 0

    with open(bak, encoding="utf-8") as fin:
        for line in tqdm(fin, desc=path.name):
            rec = json.loads(line)
            n_total += 1

            wc = rec.get("word_count", len(rec.get("text", "").split()))

            if wc < min_words:
                n_short += 1
                continue
            if wc > max_words:
                n_long += 1
                continue

            h = text_hash(rec.get("text", ""))
            if h in seen_hash:
                n_dup += 1
                continue
            seen_hash.add(h)

            records.append(rec)

    # Write cleaned records back
    with open(path, "w", encoding="utf-8") as fout:
        for rec in records:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "file":      path.name,
        "total_in":  n_total,
        "removed_short": n_short,
        "removed_long":  n_long,
        "removed_dup":   n_dup,
        "total_out": len(records),
    }
    log.info(
        "%s: in=%d  short=%d  long=%d  dup=%d  out=%d",
        path.name, n_total, n_short, n_long, n_dup, len(records),
    )
    return stats


def main() -> None:
    cfg       = load_config()
    norm_dir  = BASE_DIR / cfg["paths"]["normalized"]
    min_words = cfg["clean"]["min_word_count"]
    max_words = cfg["clean"]["max_word_count"]

    all_stats = []
    for jsonl_file in sorted(norm_dir.glob("*.jsonl")):
        stats = clean_file(jsonl_file, min_words, max_words)
        all_stats.append(stats)

    log.info("clean_data.py finished.")
    for s in all_stats:
        log.info("  %-35s  %d → %d records", s["file"], s["total_in"], s["total_out"])


if __name__ == "__main__":
    main()
