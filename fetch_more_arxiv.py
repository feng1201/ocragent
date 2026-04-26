"""
fetch_more_arxiv.py — Expand arxiv abstract pool by fetching additional date ranges.

Original pool: 185 abstracts (2024-10-01 to 2024-11-30, 4 categories × 50 each).
Target: enough abstracts to build ~250 long docs → ~110 pass DecOnly>=0.90 filter.

Fetch strategy: add 2024-06 to 2024-09 (4 extra months) × 4 cats × 80 per-cat = ~1280 max.
"""
import json
import time
from pathlib import Path

import arxiv

ROOT = Path(__file__).resolve().parent
POOL_PATH = ROOT / "dataset_builder" / "data" / "raw" / "arxiv_abstracts" / "arxiv_abstracts_expanded.jsonl"
ORIG_PATH = ROOT / "dataset_builder" / "data" / "raw" / "arxiv_abstracts" / "arxiv_abstracts.jsonl"

CATEGORIES = ["cs.IT", "cs.NI", "cs.CL", "eess.SP"]
MAX_PER_CAT = 150  # per extra month-range
RANGES = [
    ("20240601", "20240930"),  # June-Sept 2024
    ("20240101", "20240531"),  # Jan-May 2024
]

def main():
    # Load existing
    seen_ids = set()
    all_records = []
    with open(ORIG_PATH, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["id"] not in seen_ids:
                seen_ids.add(rec["id"])
                all_records.append(rec)
    print(f"Loaded {len(all_records)} existing abstracts")

    client = arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=5)

    for date_from, date_to in RANGES:
        for cat in CATEGORIES:
            print(f"Fetching {cat} [{date_from} to {date_to}] max={MAX_PER_CAT}...", flush=True)
            query = arxiv.Search(
                query=f"cat:{cat} AND submittedDate:[{date_from} TO {date_to}]",
                max_results=MAX_PER_CAT,
                sort_by=arxiv.SortCriterion.SubmittedDate,
                sort_order=arxiv.SortOrder.Descending,
            )
            count = 0
            for result in client.results(query):
                if count >= MAX_PER_CAT:
                    break
                arxiv_id = result.entry_id.split("/abs/")[-1]
                if arxiv_id in seen_ids:
                    continue
                seen_ids.add(arxiv_id)
                date_str = result.published.strftime("%Y-%m-%d") if result.published else None
                all_records.append({
                    "id": arxiv_id,
                    "title": result.title.replace("\n", " ").strip(),
                    "abstract": result.summary.replace("\n", " ").strip(),
                    "authors": [str(a) for a in result.authors],
                    "categories": result.categories,
                    "published": date_str,
                    "doi": result.doi,
                    "primary_cat": cat,
                })
                count += 1
            print(f"  + {count} new  (total={len(all_records)})", flush=True)
            time.sleep(1)

    # Filter by text length: 60-400 words (match original filter)
    def word_count(s): return len(s.split())
    before = len(all_records)
    filtered = [r for r in all_records if 60 <= word_count(r["abstract"]) <= 400]
    print(f"After word-count filter: {len(filtered)}/{before}")

    with open(POOL_PATH, "w", encoding="utf-8") as f:
        for r in filtered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(filtered)} records to {POOL_PATH.name}")


if __name__ == "__main__":
    main()
