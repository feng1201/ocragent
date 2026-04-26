"""
screen_arxiv_shard.py — Sharded dual-SNR screening for parallel execution.

Usage:
  python screen_arxiv_shard.py --shard 2 --total-shards 3

Each shard processes candidates where hash(id) % total_shards == shard.
Writes to output/screen_arxiv_dual_snr_progress_shard{N}.jsonl.

IMPORTANT: shard 0 uses the existing progress file (resumes PID 3548's work).
Shards 1, 2, ... write to separate files.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import openai
import yaml
from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

SCREEN_PROG   = ROOT / "output" / "screen_arxiv_progress.jsonl"
KEEP_IDS_PATH = ROOT / "output" / "arxiv_keep_ids.txt"
V115_PATH     = ROOT / "dataset_builder" / "data" / "splits" / "arxiv_test.jsonl.bak.115"
SNR15_PROG    = ROOT / "output" / "screen_arxiv_snr15_progress.jsonl"
CFG_PATH      = ROOT / "dataset_builder" / "configs" / "llm_annotation_config.yaml"

THRESHOLD = 0.90
SEED      = 0

SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--total-shards", type=int, required=True)
    ap.add_argument("--reverse", action="store_true",
                    help="Process in reverse order (from Tier 4 bottom).")
    args = ap.parse_args()

    out_path = ROOT / "output" / f"screen_arxiv_dual_snr_progress_shard{args.shard}.jsonl"

    keep_ids = set(open(KEEP_IDS_PATH).read().split())
    with open(SCREEN_PROG) as f:
        all_cands = {json.loads(l)["id"]: json.loads(l) for l in f}

    v115_ids = set()
    if V115_PATH.exists():
        with open(V115_PATH) as f:
            v115_ids = {json.loads(l)["id"] for l in f}

    snr15 = {}
    if SNR15_PROG.exists():
        with open(SNR15_PROG) as f:
            for l in f:
                r = json.loads(l)
                snr15[r["id"]] = r

    remaining = {k: v for k, v in all_cands.items() if k not in keep_ids}

    tier1 = sorted(
        [c for c in remaining.values() if c["id"] in v115_ids],
        key=lambda c: c.get("dec_only", 0), reverse=True)
    tier3 = sorted(
        [c for c in remaining.values()
         if c["id"] in snr15
         and 0.90 <= snr15[c["id"]].get("ver_rouge", 0) < 0.95
         and c["id"] not in v115_ids],
        key=lambda c: c.get("dec_only", 0), reverse=True)
    tier4 = sorted(
        [c for c in remaining.values()
         if c["id"] not in snr15 and c["id"] not in v115_ids],
        key=lambda c: c.get("dec_only", 0), reverse=True)

    candidates = tier1 + tier3 + tier4
    if args.reverse:
        candidates = list(reversed(candidates))

    # Pick candidates where hash(id) % total_shards == shard
    my_cands = [c for i, c in enumerate(candidates)
                if (hash(c["id"]) & 0xFFFFFFFF) % args.total_shards == args.shard]
    print(f"[init] shard {args.shard}/{args.total_shards}: {len(my_cands)} candidates", flush=True)

    done = {}
    if out_path.exists():
        with open(out_path) as f:
            for l in f:
                r = json.loads(l)
                done[r["id"]] = r
    todo = [c for c in my_cands if c["id"] not in done]
    print(f"[init] {len(done)} done, {len(todo)} to screen", flush=True)

    # Also dedupe against OTHER shards' already-done progress (e.g., shard 0 is PID 3548's file)
    shard0_path = ROOT / "output" / "screen_arxiv_dual_snr_progress.jsonl"
    if args.shard != 0 and shard0_path.exists():
        with open(shard0_path) as f:
            already_by_shard0 = {json.loads(l)["id"] for l in f}
        before = len(todo)
        todo = [c for c in todo if c["id"] not in already_by_shard0]
        print(f"[init] excluded {before - len(todo)} already done by shard 0", flush=True)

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

    passed = sum(1 for r in done.values() if r.get("pass_both", False))
    fresh = 0
    t0_all = time.time()

    with open(out_path, "a", encoding="utf-8") as fout:
        for cand in todo:
            fresh += 1
            record = {"id": cand["id"], "source": "arxiv", "text": cand["text"]}
            row = {"id": cand["id"], "clean_dec_only": cand.get("dec_only", 0)}

            result = None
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

                row[f"dec_{snr_label}"] = round(dec, 4)
                row[f"ver_{snr_label}"] = round(ver, 4)
                row[f"action_{snr_label}"] = result.get("action", "error") if result else "error"
                elapsed = time.time() - t0

                tag = "OK" if ver >= THRESHOLD else "low"
                print(f"  [s{args.shard}:{fresh:3d}] {cand['id']:20s} @{snr_label}dB "
                      f"dec={dec:.3f} ver={ver:.3f} {tag} t={elapsed:.0f}s",
                      flush=True)

                if snr_label == "15" and ver < THRESHOLD:
                    row["dec_20"] = 0.0
                    row["ver_20"] = 0.0
                    row["action_20"] = "skipped"
                    print(f"  [s{args.shard}:{fresh:3d}] {cand['id']:20s} @20dB SKIPPED (15dB failed)", flush=True)
                    break

            pass_both = row.get("ver_15", 0) >= THRESHOLD and row.get("ver_20", 0) >= THRESHOLD
            row["pass_both"] = pass_both
            row["text"] = cand["text"]
            if pass_both:
                passed += 1

            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()

            tag = "PASS" if pass_both else "fail"
            print(f"  [s{args.shard}:{fresh:3d}] {cand['id']:20s} RESULT={tag}  "
                  f"v15={row.get('ver_15',0):.3f} v20={row.get('ver_20',0):.3f}  passed={passed}",
                  flush=True)

    total_t = time.time() - t0_all
    print(f"\n[done] shard {args.shard}: {fresh} screened in {total_t/60:.1f} min, {passed} passing", flush=True)


if __name__ == "__main__":
    main()
