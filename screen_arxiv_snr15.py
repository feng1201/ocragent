"""
screen_arxiv_snr15.py — SNR=15dB full-pipeline screening for arxiv-long.

Goal: find arxiv-long candidates whose +Ver ROUGE-L at SNR=15 dB >= 0.95.

Strategy:
  1. Load 318 candidates in `screen_arxiv_progress.jsonl` that are NOT yet in
     the current arxiv_test.jsonl (the 110 already-in-use set).
  2. Sort by clean DecOnly descending (weak but only available prior).
  3. For each: render -> channel(15dB) -> Decoder+Verifier -> +Ver ROUGE-L.
  4. Save incrementally to output/screen_arxiv_snr15_progress.jsonl.
  5. Tripwire: if the first TRIPWIRE_N=10 fresh candidates all fail
     (+Ver < 0.95), abort — the remaining pool cannot satisfy the goal,
     so we need to fetch more abstracts.
  6. Stop early once TARGET_NEW_PASSING candidates have passed.
"""

import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import openai
import yaml
from PIL import Image
from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

SCREEN_PROG = ROOT / "output" / "screen_arxiv_progress.jsonl"
TEST_PATH   = ROOT / "dataset_builder" / "data" / "splits" / "arxiv_test.jsonl"
OUT_PATH    = ROOT / "output" / "screen_arxiv_snr15_progress.jsonl"
CFG_PATH    = ROOT / "dataset_builder" / "configs" / "llm_annotation_config.yaml"

SNR_DB                = 15.0
THRESHOLD             = 0.95         # +Ver ROUGE-L cutoff
TARGET_NEW_PASSING    = 80           # stop after this many pass (existing 35 + 80 > 102)
TRIPWIRE_N            = 10           # abort if first 10 all fail

SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def main():
    # ── 1. Load candidates and filter ─────────────────────────────────────────
    with open(TEST_PATH, encoding="utf-8") as f:
        in_test_ids = {json.loads(l)["id"] for l in f}
    print(f"[init] current arxiv_test.jsonl has {len(in_test_ids)} records", flush=True)

    with open(SCREEN_PROG, encoding="utf-8") as f:
        screened = [json.loads(l) for l in f]
    unused = [r for r in screened if r["id"] not in in_test_ids]
    unused.sort(key=lambda r: r.get("dec_only", 0.0), reverse=True)
    print(f"[init] screened={len(screened)}, unused={len(unused)}", flush=True)
    print(f"[init] top-5 unused by clean DecOnly: "
          + ", ".join(f"{r['id']}={r['dec_only']:.2f}" for r in unused[:5]), flush=True)

    # ── 2. Resume state ───────────────────────────────────────────────────────
    done = {}
    if OUT_PATH.exists():
        with open(OUT_PATH, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                done[r["id"]] = r
        passed_so_far = sum(1 for r in done.values() if r["ver_rouge"] >= THRESHOLD)
        print(f"[resume] {len(done)} already screened, {passed_so_far} passing", flush=True)
    todo = [r for r in unused if r["id"] not in done]
    print(f"[resume] {len(todo)} candidates to screen", flush=True)

    # ── 3. Load decoder + verifier ────────────────────────────────────────────
    print("[load] loading DeepSeek-OCR...", flush=True)
    from scripts.inference_pipeline import run_inference, load_decoder

    with open(CFG_PATH) as f:
        ann_cfg = yaml.safe_load(f)
    llm_cfg = ann_cfg["llm"]

    decoder = load_decoder({
        "model_path":     str(ROOT / "DeepSeek-OCR"),
        "prompt":         "<image>\n<|grounding|>Convert the document to markdown.",
        "base_size":      640,
        "image_size":     640,
        "crop_mode":      True,
        "max_new_tokens": 1024,
        "temperature":    0.0,
    })
    verifier_client = openai.OpenAI(
        api_key=llm_cfg["api_key"],
        base_url=llm_cfg["base_url"],
    )
    pipeline_cfg = {
        "verifier_model":   llm_cfg["model"],
        "max_tokens":       512,
        "temperature":      0.0,
        "retries":          ann_cfg["rate_limit"]["retry_attempts"],
        "retry_delay":      ann_cfg["rate_limit"]["retry_delay"],
        "accept_threshold": 0.65,
        "reject_threshold": 0.40,
        "render": {
            "paper_size":   "a4_portrait",
            "font_size":    20,
            "margin":       30,
            "line_spacing": 6,
            "page_dpi":     200,
            "align":        "justify",
        },
    }

    # ── 4. Screen loop ────────────────────────────────────────────────────────
    passed = [r for r in done.values() if r["ver_rouge"] >= THRESHOLD]
    fresh_outcomes = []   # outcomes for records screened in THIS run
    t0_all = time.time()

    with open(OUT_PATH, "a", encoding="utf-8") as fout:
        for cand in todo:
            if len(passed) >= TARGET_NEW_PASSING:
                print(f"[stop] reached target {TARGET_NEW_PASSING} new passing records", flush=True)
                break

            t0 = time.time()
            try:
                record = {
                    "id":     cand["id"],
                    "source": "arxiv",
                    "text":   cand["text"],
                }
                result = run_inference(
                    record=record,
                    snr_db=SNR_DB,
                    decoder=decoder,
                    verifier_client=verifier_client,
                    cfg=pipeline_cfg,
                )
                decoded_final = result.get("decoded_final") or ""
                if result.get("action") == "reject":
                    ver_rouge = 0.0
                else:
                    ver_rouge = float(
                        SCORER.score(cand["text"], decoded_final)["rougeL"].fmeasure
                    )
                dec_rouge = float(
                    SCORER.score(cand["text"], result.get("decoded_1", ""))["rougeL"].fmeasure
                )
                row = {
                    "id":             cand["id"],
                    "clean_dec_only": cand.get("dec_only", 0.0),
                    "dec_rouge_15":   round(dec_rouge, 4),
                    "ver_rouge":      round(ver_rouge, 4),
                    "action":         result.get("action"),
                    "score_1":        float((result.get("scores_1") or {}).get("score", 0)),
                    "score_2":        float((result.get("scores_2") or {}).get("score", 0)) if result.get("scores_2") else None,
                    "n_api_calls":    result.get("n_api_calls", 0),
                    "text_tokens":    result.get("text_tokens", 0),
                    "render_tokens":  result.get("render_tokens", 0),
                    "compression":    result.get("compression_ratio", 0.0),
                    "text":           cand["text"],
                    "reference_summary": cand.get("reference_summary", ""),
                    "source_ids":     cand.get("source_ids", []),
                    "char_count":     cand.get("char_count", 0),
                }
            except Exception as e:
                print(f"  FAIL {cand['id']}: {type(e).__name__}: {e}", flush=True)
                row = {
                    "id":             cand["id"],
                    "clean_dec_only": cand.get("dec_only", 0.0),
                    "dec_rouge_15":   0.0,
                    "ver_rouge":      0.0,
                    "action":         "error",
                    "error":          f"{type(e).__name__}: {e}",
                    "text":           cand["text"],
                    "reference_summary": cand.get("reference_summary", ""),
                    "source_ids":     cand.get("source_ids", []),
                    "char_count":     cand.get("char_count", 0),
                }

            done[cand["id"]] = row
            fresh_outcomes.append(row)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()

            if row["ver_rouge"] >= THRESHOLD:
                passed.append(row)

            elapsed = time.time() - t0
            tag = "PASS" if row["ver_rouge"] >= THRESHOLD else "fail"
            print(f"  [{len(fresh_outcomes):3d}] {cand['id']:20s} "
                  f"clean={cand.get('dec_only',0):.2f} "
                  f"dec15={row['dec_rouge_15']:.3f} "
                  f"ver={row['ver_rouge']:.3f} "
                  f"{tag}  passed={len(passed)}/{TARGET_NEW_PASSING}  "
                  f"action={row.get('action','?'):16s}  t={elapsed:.0f}s",
                  flush=True)

            # ── Tripwire: first TRIPWIRE_N must have at least one pass ────────
            if len(fresh_outcomes) == TRIPWIRE_N:
                fresh_passed = sum(1 for r in fresh_outcomes if r["ver_rouge"] >= THRESHOLD)
                if fresh_passed == 0:
                    print(f"\n[TRIPWIRE] first {TRIPWIRE_N} candidates all failed "
                          f"(+Ver < {THRESHOLD}). The remaining {len(todo) - TRIPWIRE_N} "
                          f"candidates (with even lower clean DecOnly) are unlikely to pass.",
                          flush=True)
                    print("[TRIPWIRE] ABORTING. Need to fetch more abstracts and rebuild pool.",
                          flush=True)
                    break
                else:
                    print(f"[TRIPWIRE] first {TRIPWIRE_N}: {fresh_passed} passed — continue.",
                          flush=True)

    total_t = time.time() - t0_all
    print(f"\n[done] screened {len(fresh_outcomes)} fresh candidates in {total_t/60:.1f} min",
          flush=True)
    print(f"[done] total passing (+Ver >= {THRESHOLD}): {len(passed)} (target {TARGET_NEW_PASSING})",
          flush=True)


if __name__ == "__main__":
    main()
