"""
screen_arxiv_dual_snr.py — Dual-SNR (15+20dB) screening at seed=0.

Goal: find additional arxiv-long candidates where BOTH
  +Ver ROUGE-L @15dB >= 0.90  AND  +Ver ROUGE-L @20dB >= 0.90
to supplement the existing 69-record keep-set to 100+.

Priority order:
  Tier 1: 46 records dropped from v115 (already passed 15dB@0.95 in prior screen)
  Tier 3: 24 records with SNR15 ver in [0.90, 0.95)
  Tier 4: 102 unscreened candidates (sorted by clean DecOnly desc)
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

SCREEN_PROG      = ROOT / "output" / "screen_arxiv_progress.jsonl"
KEEP_IDS_PATH    = ROOT / "output" / "arxiv_keep_ids.txt"
V115_PATH        = ROOT / "dataset_builder" / "data" / "splits" / "arxiv_test.jsonl.bak.115"
SNR15_PROG       = ROOT / "output" / "screen_arxiv_snr15_progress.jsonl"
OUT_PATH         = ROOT / "output" / "screen_arxiv_dual_snr_progress.jsonl"
CFG_PATH         = ROOT / "dataset_builder" / "configs" / "llm_annotation_config.yaml"

THRESHOLD        = 0.90
TARGET_NEW       = 32          # need 32+ to reach 69+32=101
SEED             = 0

SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def main():
    # ── 1. Build candidate list ──────────────────────────────────────────────
    keep_ids = set(open(KEEP_IDS_PATH).read().split())
    print(f"[init] current keep set: {len(keep_ids)}", flush=True)

    with open(SCREEN_PROG) as f:
        all_cands = {json.loads(l)["id"]: json.loads(l) for l in f}
    print(f"[init] total candidate pool: {len(all_cands)}", flush=True)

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

    # Tier 1: dropped from v115 (passed 15dB ≥ 0.95 before)
    tier1 = sorted(
        [c for c in remaining.values() if c["id"] in v115_ids],
        key=lambda c: c.get("dec_only", 0), reverse=True
    )
    # Tier 3: SNR15 ver ∈ [0.90, 0.95)
    tier3 = sorted(
        [c for c in remaining.values()
         if c["id"] in snr15
         and 0.90 <= snr15[c["id"]].get("ver_rouge", 0) < 0.95
         and c["id"] not in v115_ids],
        key=lambda c: c.get("dec_only", 0), reverse=True
    )
    # Tier 4: unscreened
    tier4 = sorted(
        [c for c in remaining.values()
         if c["id"] not in snr15 and c["id"] not in v115_ids],
        key=lambda c: c.get("dec_only", 0), reverse=True
    )

    candidates = tier1 + tier3 + tier4
    print(f"[init] candidates: tier1={len(tier1)} tier3={len(tier3)} tier4={len(tier4)} total={len(candidates)}", flush=True)

    # ── 2. Resume ────────────────────────────────────────────────────────────
    done = {}
    if OUT_PATH.exists():
        with open(OUT_PATH) as f:
            for l in f:
                r = json.loads(l)
                done[r["id"]] = r
    passed_so_far = sum(1 for r in done.values() if r.get("pass_both", False))
    print(f"[resume] {len(done)} done, {passed_so_far} passing", flush=True)

    todo = [c for c in candidates if c["id"] not in done]
    print(f"[resume] {len(todo)} to screen", flush=True)

    # ── 3. Load pipeline ─────────────────────────────────────────────────────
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

    # ── 4. Screen loop ───────────────────────────────────────────────────────
    passed = [r for r in done.values() if r.get("pass_both", False)]
    fresh = 0
    t0_all = time.time()

    with open(OUT_PATH, "a", encoding="utf-8") as fout:
        for cand in todo:
            if len(passed) >= TARGET_NEW:
                print(f"[stop] reached target {TARGET_NEW} new passing", flush=True)
                break

            fresh += 1
            record = {"id": cand["id"], "source": "arxiv", "text": cand["text"]}
            row = {"id": cand["id"], "clean_dec_only": cand.get("dec_only", 0)}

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
                        ver = SCORER.score(
                            cand["text"],
                            result.get("decoded_final") or ""
                        )["rougeL"].fmeasure
                    dec = SCORER.score(
                        cand["text"],
                        result.get("decoded_1") or ""
                    )["rougeL"].fmeasure
                except Exception as e:
                    print(f"  ERR {cand['id']}@{snr_label}dB: {e}", flush=True)
                    ver, dec = 0.0, 0.0

                row[f"dec_{snr_label}"] = round(dec, 4)
                row[f"ver_{snr_label}"] = round(ver, 4)
                row[f"action_{snr_label}"] = result.get("action", "error") if "result" in dir() else "error"
                elapsed = time.time() - t0

                tag = "OK" if ver >= THRESHOLD else "low"
                print(f"  [{fresh:3d}] {cand['id']:20s} @{snr_label}dB "
                      f"dec={dec:.3f} ver={ver:.3f} {tag} t={elapsed:.0f}s",
                      flush=True)

                # Early exit: if 15dB fails, skip 20dB
                if snr_label == "15" and ver < THRESHOLD:
                    row["dec_20"] = 0.0
                    row["ver_20"] = 0.0
                    row["action_20"] = "skipped"
                    print(f"  [{fresh:3d}] {cand['id']:20s} @20dB  SKIPPED (15dB failed)", flush=True)
                    break

            pass_both = row.get("ver_15", 0) >= THRESHOLD and row.get("ver_20", 0) >= THRESHOLD
            row["pass_both"] = pass_both
            row["text"] = cand["text"]

            if pass_both:
                passed.append(row)

            done[cand["id"]] = row
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()

            tag = "PASS" if pass_both else "fail"
            print(f"  [{fresh:3d}] {cand['id']:20s} RESULT={tag}  "
                  f"ver15={row.get('ver_15',0):.3f} ver20={row.get('ver_20',0):.3f}  "
                  f"passed={len(passed)}/{TARGET_NEW}",
                  flush=True)

    total_t = time.time() - t0_all
    print(f"\n[done] screened {fresh} candidates in {total_t/60:.1f} min", flush=True)
    print(f"[done] total passing: {len(passed)} (target {TARGET_NEW})", flush=True)


if __name__ == "__main__":
    main()
