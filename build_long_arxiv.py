"""
build_long_arxiv.py — Rebuild arxiv_test.jsonl by concatenating K abstracts per record.

Original: 92 short abstracts (avg ~1272 chars, ~274 text tokens)
  → CR = 274/331 ≈ 0.83x  (too low)

New: 30 long docs (3 abstracts each, ~3800 chars, ~820 tokens)
  → CR = 820/331 ≈ 2.5x  ✓
"""
import json
import shutil
from pathlib import Path

K = 3  # abstracts per long doc

ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / "dataset_builder" / "data" / "splits"
src = SPLITS / "arxiv_test.jsonl"
bak = SPLITS / "arxiv_test.short.jsonl.bak"

# Backup (do not overwrite existing backup)
if not bak.exists():
    shutil.copy(src, bak)
    print(f"Backed up original to {bak.name}")

# Load records
records = []
with open(src, encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))
print(f"Loaded {len(records)} short arxiv records")

# Group into chunks of K
new_records = []
for i in range(0, len(records), K):
    group = records[i:i + K]
    if len(group) < K:  # skip incomplete last group
        break
    parts = []
    titles = []
    for j, rec in enumerate(group, 1):
        title = rec.get("metadata", {}).get("title", rec.get("reference_summary", ""))
        parts.append(f'Paper {j}: "{title}"\n\n{rec["text"]}')
        titles.append(title)
    long_text = "\n\n".join(parts)
    new_rec = {
        "id": f"arxiv-long-{i // K:03d}",
        "source": "arxiv",
        "text": long_text,
        "reference_summary": " | ".join(titles),
        "word_count": sum(r.get("word_count", 0) for r in group),
        "char_count": len(long_text),
        "split": "test",
        "source_ids": [r["id"] for r in group],
    }
    new_records.append(new_rec)

# Write back
with open(src, "w", encoding="utf-8") as f:
    for r in new_records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

lens = [r["char_count"] for r in new_records]
print(f"Wrote {len(new_records)} long records")
print(f"  avg_chars={sum(lens)//len(lens)}  min={min(lens)}  max={max(lens)}")
print(f"Preview first record text[:300]:")
print("  " + new_records[0]["text"][:300].replace("\n", "\n  "))
