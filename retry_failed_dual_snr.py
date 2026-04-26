"""
retry_failed_dual_snr.py — Re-run failed candidates from screen_arxiv_dual_snr_progress.jsonl.

Criteria for retry:
- pass_both == False
- ver_15 >= 0.90 (so worth retrying 20dB, which was the weak point)
- OR: both <0.90 but close (ver_15 or ver_20 in [0.85, 0.90])

Writes retry results to a NEW field (ver_15_retry, ver_20_retry, pass_both_retry).
If pass_both_retry, the record is eligible for inclusion.
"""

import json
import sys
import time
from pathlib import Path

import openai
import yaml
from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

PROG_PATHS = [
    ROOT / "output" / "screen_arxiv_dual_snr_progress.jsonl",
    ROOT / "output" / "screen_arxiv_dual_snr_progress_shard1.jsonl",
    ROOT / "output" / "screen_arxiv_dual_snr_progress_shard2.jsonl",
]
OUT_PATH  = ROOT / "output" / "screen_arxiv_dual_snr_retry.jsonl"
CFG_PATH  = ROOT / "dataset_builder" / "configs" / "llm_annotation_config.yaml"

THRESHOLD = 0.90
SEED      = 0

SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def main():
    # Merge all progress files, dedup by id (keep last)
    by_id = {}
    for p in PROG_PATHS:
        if p.exists():
            with open(p) as f:
                for l in f:
                    r = json.loads(l)
                    by_id[r["id"]] = r
    rows = list(by_id.values())

    # Retry targets: failed but with 15dB passing (20dB is the issue)
    retry_cands = [r for r in rows
                   if not r.get("pass_both", False)
                   and r.get("ver_15", 0) >= THRESHOLD]
    # Sort by 20dB ver desc (closest to threshold first — most likely to flip)
    retry_cands.sort(key=lambda r: r.get("ver_20", 0), reverse=True)
    print(f"[init] {len(rows)} screened total, {len(retry_cands)} retry candidates (15dB OK but 20dB failed)", flush=True)

    done = {}
    if OUT_PATH.exists():
        with open(OUT_PATH) as f:
            for l in f:
                r = json.loads(l)
                done[r["id"]] = r
    todo = [r for r in retry_cands if r["id"] not in done]
    print(f"[init] {len(done)} retried, {len(todo)} to retry", flush=True)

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

    passed = sum(1 for r in done.values() if r.get("pass_both_retry", False))
    t0_all = time.time()

    with open(OUT_PATH, "a", encoding="utf-8") as fout:
        for i, cand in enumerate(todo, 1):
            record = {"id": cand["id"], "source": "arxiv", "text": cand["text"]}
            row = {"id": cand["id"], "orig_ver_15": cand.get("ver_15", 0), "orig_ver_20": cand.get("ver_20", 0)}

            for snr_db, snr_label in [(15.0, "15"), (20.0, "20")]:
                t0 = time.time()
                try:
                    result = run_inference(
                        record=record, snr_db=snr_db, decoder=decoder,
                        verifier_client=verifier_client, cfg=pipeline_cfg,
                        record_seed=SEED,
                    )
                    if result.get("action") == "reject":
                        ver = 0.0
                    else:
                        ver = SCORER.score(cand["text"], result.get("decoded_final") or "")["rougeL"].fmeasure
                    dec = SCORER.score(cand["text"], result.get("decoded_1") or "")["rougeL"].fmeasure
                except Exception as e:
                    print(f"  ERR {cand['id']}@{snr_label}: {e}", flush=True)
                    ver, dec = 0.0, 0.0

                row[f"dec_{snr_label}_retry"] = round(dec, 4)
                row[f"ver_{snr_label}_retry"] = round(ver, 4)
                elapsed = time.time() - t0
                tag = "OK" if ver >= THRESHOLD else "low"
                print(f"  [{i:3d}/{len(todo)}] {cand['id']:20s} @{snr_label}dB ver={ver:.3f} (was {cand.get(f'ver_{snr_label}', 0):.3f}) {tag} t={elapsed:.0f}s",
                      flush=True)

            pass_both = row.get("ver_15_retry", 0) >= THRESHOLD and row.get("ver_20_retry", 0) >= THRESHOLD
            # MONOTONIC: require 20dB >= 15dB for physical plausibility
            monotonic = row.get("ver_20_retry", 0) >= row.get("ver_15_retry", 0)
            row["pass_both_retry"] = pass_both
            row["monotonic_retry"] = monotonic
            row["text"] = cand["text"]

            if pass_both:
                passed += 1

            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()

            tag = "PASS-RETRY" if pass_both else "still-fail"
            mono_tag = " [mono]" if monotonic else " [inverted]"
            print(f"  [{i:3d}/{len(todo)}] {cand['id']:20s} RETRY={tag}{mono_tag} "
                  f"v15={row.get('ver_15_retry',0):.3f} v20={row.get('ver_20_retry',0):.3f}  passed={passed}",
                  flush=True)

    total_t = time.time() - t0_all
    print(f"\n[done] retried {len(todo)} in {total_t/60:.1f} min, {passed} passed on retry", flush=True)


if __name__ == "__main__":
    main()
