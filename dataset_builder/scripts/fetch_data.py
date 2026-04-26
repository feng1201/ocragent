"""
fetch_data.py
-------------
Loads data from two sources:

1. DailyMail stories — from the LOCAL tgz archive
   (no download needed, no API key, no cost)
   File: /root/DeepSeek-OCR/dataset/cnn/dailymail_stories.tgz
   Format: .story files with @highlight markers for summaries

2. arXiv abstracts — via the free public arXiv API
   (no API key, no cost)
   Categories: cs.IT, cs.NI, cs.CL, eess.SP
   ~50 records per category, Oct–Nov 2024 window

Outputs are saved as JSONL files under data/raw/.
"""

import io
import json
import logging
import random
import tarfile
import time
from pathlib import Path

import arxiv
import yaml
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).parent
BASE_DIR   = SCRIPT_DIR.parent
CFG_PATH   = BASE_DIR / "configs" / "builder_config.yaml"


def load_config() -> dict:
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)


# ── .story file parser ────────────────────────────────────────────────────────

def parse_story(content: str) -> tuple[str, str]:
    """
    Parse a CNN/DailyMail .story file.
    Returns (article_text, highlights_text).
    The @highlight lines are the reference summaries.
    """
    lines     = content.strip().splitlines()
    article   = []
    highlights = []
    in_highlight = False

    for line in lines:
        line = line.strip()
        if line.startswith("@highlight"):
            in_highlight = True
            continue
        if not line:
            continue
        if in_highlight:
            highlights.append(line)
        else:
            article.append(line)

    return " ".join(article), " ".join(highlights)


# ── DailyMail ─────────────────────────────────────────────────────────────────

def fetch_dailymail(cfg: dict) -> None:
    src_cfg  = cfg["sources"]["dailymail"]
    tgz_path = Path(src_cfg["local_tgz"])
    out_dir  = BASE_DIR / cfg["paths"]["raw_dailymail"]
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "dailymail.jsonl"

    if not tgz_path.exists():
        log.error("DailyMail archive not found: %s", tgz_path)
        return

    log.info("Reading DailyMail archive: %s", tgz_path)

    # First, collect all story member names (dailymail/stories/*.story only)
    log.info("Scanning archive for story files…")
    with tarfile.open(tgz_path, "r:gz") as tar:
        all_members = [
            m for m in tar.getmembers()
            if m.name.endswith(".story")
            and "dailymail/stories/" in m.name
        ]

    log.info("  Found %d story files in archive.", len(all_members))

    # Reproducible random sample
    seed        = src_cfg.get("seed", cfg["project"]["seed"])
    sample_size = src_cfg.get("sample_size", 200)
    rng         = random.Random(seed)
    sampled     = rng.sample(all_members, min(sample_size, len(all_members)))

    log.info("  Sampling %d stories (seed=%d)…", len(sampled), seed)

    records  = []
    min_w    = src_cfg.get("min_words", 80)
    max_w    = src_cfg.get("max_words", 1200)
    skipped  = 0

    with tarfile.open(tgz_path, "r:gz") as tar:
        for member in tqdm(sampled, desc="DailyMail stories"):
            try:
                f       = tar.extractfile(member)
                content = f.read().decode("utf-8", errors="replace")
            except Exception as exc:
                log.debug("Failed to read %s: %s", member.name, exc)
                skipped += 1
                continue

            article, highlights = parse_story(content)
            if not article:
                skipped += 1
                continue

            wc = len(article.split())
            if wc < min_w or wc > max_w:
                skipped += 1
                continue

            story_id = Path(member.name).stem
            records.append({
                "id":        story_id,
                "article":   article,
                "highlights": highlights,
                "member":    member.name,
            })

    # If filtering removed too many, top-up with extra samples
    if len(records) < sample_size and len(records) < len(all_members):
        log.info("After filtering: %d records (target %d). Sampling more…",
                 len(records), sample_size)
        sampled_ids = {r["id"] for r in records}
        remaining   = [m for m in all_members
                       if Path(m.name).stem not in sampled_ids
                       and m not in sampled]
        rng.shuffle(remaining)
        with tarfile.open(tgz_path, "r:gz") as tar:
            for member in tqdm(remaining, desc="DailyMail top-up"):
                if len(records) >= sample_size:
                    break
                try:
                    f       = tar.extractfile(member)
                    content = f.read().decode("utf-8", errors="replace")
                except Exception:
                    continue
                article, highlights = parse_story(content)
                if not article:
                    continue
                wc = len(article.split())
                if wc < min_w or wc > max_w:
                    continue
                story_id = Path(member.name).stem
                records.append({
                    "id":        story_id,
                    "article":   article,
                    "highlights": highlights,
                    "member":    member.name,
                })

    with open(out_path, "w", encoding="utf-8") as fout:
        for rec in records:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    log.info("DailyMail fetch complete: %d records saved → %s  (skipped %d)",
             len(records), out_path, skipped)


# ── arXiv ─────────────────────────────────────────────────────────────────────

def fetch_arxiv(cfg: dict) -> None:
    src_cfg  = cfg["sources"]["arxiv"]
    out_dir  = BASE_DIR / cfg["paths"]["raw_arxiv"]
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("Fetching arXiv abstracts via public API (free, no key required)…")

    client = arxiv.Client(
        page_size=100,
        delay_seconds=3.0,
        num_retries=5,
    )

    categories  = src_cfg["categories"]
    max_per_cat = src_cfg.get("max_per_category", 50)
    date_from   = src_cfg.get("date_from", "2024-10-01")
    date_to     = src_cfg.get("date_to",   "2024-11-30")

    all_records = []
    seen_ids    = set()

    for cat in categories:
        log.info("  Category: %s  (target %d records, %s to %s)",
                 cat, max_per_cat, date_from, date_to)

        # Use arXiv query syntax to filter by date range directly
        # Format: submittedDate:[YYYYMMDD TO YYYYMMDD]
        date_from_compact = date_from.replace("-", "")
        date_to_compact   = date_to.replace("-", "")
        query = arxiv.Search(
            query=f"cat:{cat} AND submittedDate:[{date_from_compact} TO {date_to_compact}]",
            max_results=max_per_cat,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending,
        )

        count = 0
        for result in tqdm(client.results(query),
                           desc=f"arXiv {cat}", total=max_per_cat):
            if count >= max_per_cat:
                break

            submitted = result.published
            date_str = submitted.strftime("%Y-%m-%d") if submitted else None

            arxiv_id = result.entry_id.split("/abs/")[-1]
            if arxiv_id in seen_ids:
                continue
            seen_ids.add(arxiv_id)

            all_records.append({
                "id":          arxiv_id,
                "title":       result.title.replace("\n", " ").strip(),
                "abstract":    result.summary.replace("\n", " ").strip(),
                "authors":     [str(a) for a in result.authors],
                "categories":  result.categories,
                "published":   date_str,
                "doi":         result.doi,
                "primary_cat": cat,
            })
            count += 1

        log.info("    → %d records for %s", count, cat)
        time.sleep(1)

    out_path = out_dir / "arxiv_abstracts.jsonl"
    with open(out_path, "w", encoding="utf-8") as fout:
        for rec in all_records:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    log.info("arXiv fetch complete: %d total records → %s", len(all_records), out_path)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    cfg = load_config()

    if cfg["sources"]["dailymail"]["enabled"]:
        fetch_dailymail(cfg)
    else:
        log.info("DailyMail fetch disabled in config.")

    if cfg["sources"]["arxiv"]["enabled"]:
        fetch_arxiv(cfg)
    else:
        log.info("arXiv fetch disabled in config.")

    log.info("fetch_data.py finished.")


if __name__ == "__main__":
    main()
