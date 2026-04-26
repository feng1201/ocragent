"""
run_ablation.py
---------------
Run our method (Decoder+Verifier) on both datasets × 3 SNR levels.
Each record produces both decoded_1 (Decoder-Only) and decoded_final (Decoder+Verifier).
Results are saved incrementally and support resume.

Progress is printed to stdout for monitoring via:
    tail -f /root/OCR/output/ablation_log.txt

Usage:
    python run_ablation.py                        # Full run
    python run_ablation.py --n-records 10         # Quick test
    python run_ablation.py --dataset dailymail    # Single dataset
    python run_ablation.py --snr 15               # Single SNR
"""

import argparse
import json
import logging
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import openai
import yaml


def _snr_arg(s: str) -> float:
    """Parse an SNR argument: accepts a float, or 'clean'/'inf' for noiseless."""
    if s.strip().lower() in ("clean", "inf", "infinity", "noiseless"):
        return float("inf")
    return float(s)


def _snr_label(snr) -> str:
    """Human/filename label for an SNR: 'clean' for non-finite, else '15dB'."""
    if snr is None or not math.isfinite(float(snr)):
        return "clean"
    return f"{int(snr)}dB"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

SPLITS_DIR = ROOT / "dataset_builder" / "data" / "splits"
OUT_DIR = ROOT / "output" / "experiments"

try:
    from rouge_score import rouge_scorer as _rs
    _scorer = _rs.RougeScorer(["rougeL"], use_stemmer=False)
    def rouge_l(ref, hyp):
        if not ref or not hyp:
            return 0.0
        return round(float(_scorer.score(ref, hyp)["rougeL"].fmeasure), 4)
except ImportError:
    def rouge_l(ref, hyp):
        ref_w, hyp_w = set(ref.lower().split()), set(hyp.lower().split())
        if not ref_w or not hyp_w:
            return 0.0
        tp = len(ref_w & hyp_w)
        p, r = tp / len(hyp_w), tp / len(ref_w)
        return round(2 * p * r / (p + r + 1e-9), 4)


def load_decoder_and_client():
    """Load DeepSeek-OCR decoder and verifier API client."""
    from scripts.inference_pipeline import load_decoder

    cfg_path = ROOT / "dataset_builder" / "configs" / "llm_annotation_config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        ann_cfg = yaml.safe_load(f)
    llm_cfg = ann_cfg["llm"]

    pipeline_cfg = {
        "verifier_model": llm_cfg["model"],
        "max_tokens": 512, "temperature": 0.0,
        "retries": 3, "retry_delay": 5,
        "accept_threshold": 0.65, "reject_threshold": 0.40,
        "render": {"paper_size": "a4_portrait", "font_size": 20, "margin": 30,
                   "line_spacing": 6, "page_dpi": 200, "align": "justify"},
    }

    verifier_client = openai.OpenAI(
        api_key=llm_cfg["api_key"], base_url=llm_cfg["base_url"],
        timeout=120,
    )

    decoder = load_decoder({
        "model_path": str(ROOT / "DeepSeek-OCR"),
        "prompt": "<image>\n<|grounding|>Convert the document to markdown.",
        "base_size": 640, "image_size": 640, "crop_mode": True,
        "max_new_tokens": 1024, "temperature": 0.0,
    })

    return decoder, verifier_client, pipeline_cfg


def run_one_cell(decoder, verifier_client, pipeline_cfg, dataset, snr, n_records, seed):
    """Run one cell: dataset × SNR. Returns results list."""
    from scripts.inference_pipeline import run_inference

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    label = _snr_label(snr)
    out_path = OUT_DIR / f"ours_{dataset}_snr_{label}.jsonl"

    # Load test records
    test_path = SPLITS_DIR / f"{dataset}_test.jsonl"
    records = []
    with open(test_path, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    if n_records < len(records):
        rng = random.Random(seed)
        rng.shuffle(records)
        records = records[:n_records]

    # Resume: load existing results
    done_ids = set()
    results = []
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                results.append(r)
                done_ids.add(r["record_id"])
        log.info(f"Resumed {len(results)} records for {dataset}@{label}")

    remaining = [r for r in records if r["id"] not in done_ids]
    total = len(records)
    done = len(done_ids)

    if not remaining:
        log.info(f"[{dataset}@{label}] Already complete ({done}/{total})")
        return results

    log.info(f"[{dataset}@{label}] Running {len(remaining)} remaining (of {total} total)")

    with open(out_path, "a", encoding="utf-8") as fout:
        for i, rec in enumerate(remaining):
            idx = done + i + 1
            log.info(f"[{dataset}@{label}] [{idx}/{total}] {rec['id']}")
            t0 = time.time()

            try:
                result = run_inference(
                    record=rec, snr_db=snr, decoder=decoder,
                    verifier_client=verifier_client, cfg=pipeline_cfg,
                    record_seed=seed,
                )
            except Exception as e:
                log.error(f"  FAILED: {e}")
                result = {
                    "record_id": rec["id"], "source": dataset, "snr_db": snr,
                    "action": "error", "decoded_1": "", "decoded_final": "",
                    "scores_1": None, "scores_2": None, "n_api_calls": 0,
                    "text_tokens": 0, "render_tokens": 0, "compression_ratio": 0,
                    "error": str(e),
                }

            elapsed = time.time() - t0

            # Compute ROUGE for logging
            orig = rec["text"]
            d1 = result.get("decoded_1", "")
            df = result.get("decoded_final", "")
            r_d1 = rouge_l(orig, d1)
            r_df = rouge_l(orig, df) if result.get("action") != "reject" else 0.0
            cr = result.get("compression_ratio", 0)

            # PROGRESS LINE (for monitoring)
            print(f"PROGRESS|{dataset}|{label}|{idx}/{total}|"
                  f"action={result['action']}|dec_only={r_d1:.4f}|+ver={r_df:.4f}|"
                  f"CR={cr:.2f}x|{elapsed:.0f}s", flush=True)

            result["source"] = dataset
            results.append(result)

            # Write incrementally (no original_text to save space)
            row = {k: v for k, v in result.items() if k != "original_text"}
            # JSON doesn't support Infinity — store clean channel as sentinel
            if isinstance(row.get("snr_db"), float) and not math.isfinite(row["snr_db"]):
                row["snr_db"] = None
                row["clean"] = True
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()

            time.sleep(1)

    # Cell summary
    originals = {}
    with open(test_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            originals[r["id"]] = r["text"]

    d1_scores = []
    df_scores = []
    crs = []
    for r in results:
        orig = originals.get(r.get("record_id", ""), "")
        if not orig:
            continue
        d1_scores.append(rouge_l(orig, r.get("decoded_1", "")))
        if r.get("action") not in ("reject", "error"):
            df_scores.append(rouge_l(orig, r.get("decoded_final", "")))
        cr = r.get("compression_ratio", 0)
        if cr > 0:
            crs.append(cr)

    n_reject = sum(1 for r in results if r.get("action") == "reject")
    print(f"SUMMARY|{dataset}|{label}|N={len(results)}|"
          f"DecOnly={np.mean(d1_scores)*100:.2f}%|"
          f"+Ver={np.mean(df_scores)*100:.2f}%|"
          f"CR={np.mean(crs):.2f}x|"
          f"Accept={100*(1-n_reject/max(len(results),1)):.0f}%",
          flush=True)

    return results


def main():
    parser = argparse.ArgumentParser(description="Run ablation experiment")
    parser.add_argument("--n-records", type=int, default=9999)
    parser.add_argument("--dataset", type=str, choices=["dailymail", "arxiv", "both"], default="both")
    parser.add_argument("--snr", type=_snr_arg, nargs="*", default=[15, 20, 25],
                        help="SNR levels in dB. Use 'clean' or 'inf' for a "
                             "truly noiseless channel (bypasses all distortion).")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    datasets = ["dailymail", "arxiv"] if args.dataset == "both" else [args.dataset]

    log.info("Loading model...")
    decoder, verifier_client, pipeline_cfg = load_decoder_and_client()
    log.info("Model loaded. Starting experiments.")

    for ds in datasets:
        for snr in args.snr:
            run_one_cell(decoder, verifier_client, pipeline_cfg,
                         ds, snr, args.n_records, args.seed)

    print("ALL_DONE", flush=True)
    log.info("All ablation experiments complete!")


if __name__ == "__main__":
    main()
