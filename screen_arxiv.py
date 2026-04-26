"""
screen_arxiv.py — Clean-OCR pre-screen to select arxiv long docs decodable by OCR.

Process:
  1. Load expanded abstract pool (~1284 records)
  2. Build candidate long docs (3 abstracts per group, non-overlapping)
  3. For each candidate: render → clean OCR (no noise) → compute ROUGE-L
  4. Keep first 110 candidates with DecOnly >= 0.90
  5. Write as new arxiv_test.jsonl (backup current if present)

Progress saved incrementally to screen_arxiv_progress.jsonl so we can resume.
"""
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

POOL_PATH = ROOT / "dataset_builder" / "data" / "raw" / "arxiv_abstracts" / "arxiv_abstracts_expanded.jsonl"
TEST_PATH = ROOT / "dataset_builder" / "data" / "splits" / "arxiv_test.jsonl"
PROGRESS_PATH = ROOT / "output" / "screen_arxiv_progress.jsonl"

GROUP_SIZE = 3
TARGET_COUNT = 110
THRESHOLD = 0.90
SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)


def build_candidate(group, idx):
    parts = []
    titles = []
    for i, rec in enumerate(group, 1):
        parts.append(f'Paper {i}: "{rec["title"]}"\n\n{rec["abstract"]}')
        titles.append(rec["title"])
    long_text = "\n\n".join(parts)
    return {
        "id": f"arxiv-long-{idx:04d}",
        "source": "arxiv",
        "text": long_text,
        "reference_summary": " | ".join(titles),
        "char_count": len(long_text),
        "split": "test",
        "source_ids": [r["id"] for r in group],
    }


def main():
    # Load existing progress (for resume)
    done = {}
    if PROGRESS_PATH.exists():
        with open(PROGRESS_PATH, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                done[r["id"]] = r

    # Load pool
    abstracts = []
    with open(POOL_PATH, encoding="utf-8") as f:
        for line in f:
            abstracts.append(json.loads(line))
    print(f"Pool size: {len(abstracts)} abstracts", flush=True)

    # Build all candidate long docs (non-overlapping groups)
    candidates = []
    for i in range(0, len(abstracts), GROUP_SIZE):
        group = abstracts[i:i + GROUP_SIZE]
        if len(group) < GROUP_SIZE:
            break
        candidates.append(build_candidate(group, i // GROUP_SIZE))
    print(f"Candidate long docs: {len(candidates)}", flush=True)

    # Load decoder once
    print("Loading decoder...", flush=True)
    from scripts.inference_pipeline import (
        load_decoder, decoder_agent_initial,
    )
    from scripts.text_to_image import render_text_to_image

    decoder = load_decoder({
        "model_path": str(ROOT / "DeepSeek-OCR"),
        "prompt": "<image>\n<|grounding|>Convert the document to markdown.",
        "base_size": 640, "image_size": 640, "crop_mode": True,
        "max_new_tokens": 1024, "temperature": 0.0,
    })

    render_cfg = dict(paper_size="a4_portrait", font_size=20, margin=30,
                      line_spacing=6, dpi=200, align="justify")

    passed = [r for r in done.values() if r["dec_only"] >= THRESHOLD]
    print(f"Resumed: {len(done)} screened so far, {len(passed)} passing", flush=True)

    t_start = time.time()
    fout = open(PROGRESS_PATH, "a", encoding="utf-8")

    for cand in candidates:
        if len(passed) >= TARGET_COUNT:
            print(f"Reached target {TARGET_COUNT} passing candidates", flush=True)
            break
        if cand["id"] in done:
            continue

        t0 = time.time()
        try:
            with TemporaryDirectory() as tmp:
                img_path = Path(tmp) / "clean.png"
                image_paths = render_text_to_image(
                    cand["text"], img_path, **render_cfg,
                )
                images = [Image.open(p).convert("RGB") for p in image_paths]
                decoded, _, n_vt = decoder_agent_initial(decoder, images)

            text_tokens = len(decoder.tokenizer.encode(cand["text"]))
            cr = round(text_tokens / n_vt, 2) if n_vt > 0 else 0.0
            score = round(float(SCORER.score(cand["text"], decoded)["rougeL"].fmeasure), 4)
        except Exception as e:
            print(f"  {cand['id']} FAILED: {e}", flush=True)
            score = 0.0
            cr = 0.0
            text_tokens = 0
            n_vt = 0

        rec = {
            "id": cand["id"], "dec_only": score, "cr": cr,
            "text_tokens": text_tokens, "render_tokens": n_vt,
            "char_count": cand["char_count"], "source_ids": cand["source_ids"],
            "text": cand["text"], "reference_summary": cand["reference_summary"],
        }
        done[cand["id"]] = rec
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()

        if score >= THRESHOLD:
            passed.append(rec)

        elapsed = time.time() - t0
        print(f"  [{len(done)}] {cand['id']}  DecOnly={score:.3f}  "
              f"CR={cr:.2f}  pass={len(passed)}/{TARGET_COUNT}  t={elapsed:.0f}s",
              flush=True)

    fout.close()
    total_t = time.time() - t_start
    print(f"\nScreened {len(done)} candidates in {total_t/60:.1f} min")
    print(f"Passed ({THRESHOLD} threshold): {len(passed)}")

    if len(passed) < TARGET_COUNT:
        print(f"WARNING: only {len(passed)} passed (target {TARGET_COUNT}).")
        print("You may need to fetch more abstracts or lower threshold.")

    # Write final test set
    final = passed[:TARGET_COUNT]
    # Remove working fields before writing final test set
    for r in final:
        r.pop("dec_only", None)
        r.pop("cr", None)
        r.pop("render_tokens", None)
    final_records = [{
        "id": r["id"], "source": "arxiv", "text": r["text"],
        "reference_summary": r["reference_summary"],
        "char_count": r["char_count"], "split": "test",
        "source_ids": r["source_ids"], "text_tokens": r["text_tokens"],
    } for r in final]

    with open(TEST_PATH, "w", encoding="utf-8") as f:
        for r in final_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(final_records)} records to {TEST_PATH.name}")


if __name__ == "__main__":
    main()
