"""
run_experiments.py
------------------
Unified experiment runner: runs our method (ablation) + all baselines
on both datasets (dailymail, arxiv) × 3 SNR levels.

Produces:
  - output/experiments/ours_*.jsonl
  - output/experiments/baseline_*.jsonl
  - output/experiments/results_summary.csv
  - output/experiments/results_summary.json

Usage:
    # Full experiment
    python run_experiments.py --n-records 50 --snr-levels 15 20 25

    # Skip our method (only baselines)
    python run_experiments.py --skip-ours --n-records 50

    # Skip baselines (only our method)
    python run_experiments.py --skip-baselines --n-records 50

    # Run specific baseline
    python run_experiments.py --skip-ours --baseline deepsc --n-records 50
"""

import argparse
import csv
import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

SPLITS_DIR = ROOT_DIR / "dataset_builder" / "data" / "splits"
OUT_DIR = ROOT_DIR / "output" / "experiments"

DATASETS = ["dailymail", "arxiv"]
DEFAULT_SNRS = [15.0, 20.0, 25.0]


# ---------------------------------------------------------------------------
# ROUGE-L helper
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_records(jsonl_path: Path) -> list[dict]:
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def load_dataset(dataset: str, split: str, n_records: int, seed: int) -> list[dict]:
    """Load n_records from a specific dataset split."""
    path = SPLITS_DIR / f"{dataset}_{split}.jsonl"
    if not path.exists():
        log.warning(f"File not found: {path}")
        return []
    records = load_records(path)
    if n_records < len(records):
        rng = random.Random(seed)
        rng.shuffle(records)
        records = records[:n_records]
    return records


# ---------------------------------------------------------------------------
# Run our method
# ---------------------------------------------------------------------------

def run_ours(records: list[dict], dataset: str, snr_levels: list[float],
             seed: int, out_dir: Path):
    """Run Decoder+Verifier pipeline on records, return results dict."""
    import openai
    import yaml
    from scripts.inference_pipeline import load_decoder, run_inference

    cfg_path = ROOT_DIR / "dataset_builder" / "configs" / "llm_annotation_config.yaml"
    with open(cfg_path) as f:
        ann_cfg = yaml.safe_load(f)
    llm_cfg = ann_cfg["llm"]

    pipeline_cfg = {
        "verifier_model": llm_cfg["model"],
        "max_tokens": 512,
        "temperature": 0.0,
        "retries": ann_cfg["rate_limit"]["retry_attempts"],
        "retry_delay": ann_cfg["rate_limit"]["retry_delay"],
        "accept_threshold": 0.65,
        "reject_threshold": 0.40,
        "render": {
            "paper_size": "a4_portrait",
            "font_size": 20,
            "margin": 30,
            "line_spacing": 6,
            "page_dpi": 200,
            "align": "justify",
        },
    }

    verifier_client = openai.OpenAI(
        api_key=llm_cfg["api_key"],
        base_url=llm_cfg["base_url"],
    )

    decoder = load_decoder({
        "model_path": str(ROOT_DIR / "DeepSeek-OCR"),
        "prompt": "<image>\n<|grounding|>Convert the document to markdown.",
        "base_size": 640,
        "image_size": 640,
        "crop_mode": True,
        "max_new_tokens": 1024,
        "temperature": 0.0,
    })

    rpm_delay = 60.0 / ann_cfg["rate_limit"].get("requests_per_minute", 15)
    all_results = {}

    for snr in snr_levels:
        snr_key = f"{dataset}_snr_{int(snr)}dB"
        out_path = out_dir / f"ours_{snr_key}.jsonl"

        # Check for existing results (resume)
        existing = []
        done_ids = set()
        if out_path.exists():
            with open(out_path, "r", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    existing.append(r)
                    done_ids.add(r["record_id"])
            log.info(f"Resumed {len(existing)} records for {snr_key}")

        results = list(existing)
        with open(out_path, "a", encoding="utf-8") as fout:
            for i, record in enumerate(records):
                if record.get("id") in done_ids:
                    continue

                log.info(f"[Ours] {dataset} SNR={snr}dB [{i+1}/{len(records)}] {record['id']}")
                t0 = time.time()

                result = run_inference(
                    record=record,
                    snr_db=snr,
                    decoder=decoder,
                    verifier_client=verifier_client,
                    cfg=pipeline_cfg,
                    record_seed=seed + i,
                )
                elapsed = time.time() - t0

                # Ensure source field
                result["source"] = dataset
                result["original_text"] = record["text"]
                results.append(result)

                # Write incrementally
                row = {k: v for k, v in result.items() if k != "original_text"}
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()

                # Rate limit
                calls = result.get("n_api_calls", 2)
                sleep_t = max(0, rpm_delay * calls - elapsed)
                if sleep_t > 0:
                    time.sleep(sleep_t)

        all_results[snr_key] = results
        # Log summary
        if results:
            dec_only = [rouge_l(r.get("original_text", ""), r.get("decoded_1", "")) for r in results if r.get("original_text")]
            with_ver = [rouge_l(r.get("original_text", ""), r.get("decoded_final", "")) for r in results if r.get("original_text") and r.get("action") != "reject"]
            log.info(f"  {snr_key}: Decoder-Only ROUGE={np.mean(dec_only):.4f}, "
                     f"With-Verifier ROUGE={np.mean(with_ver):.4f if with_ver else 0:.4f}, "
                     f"CR={np.mean([r.get('compression_ratio', 0) for r in results]):.2f}x")

    return all_results


# ---------------------------------------------------------------------------
# Run baselines (per-dataset)
# ---------------------------------------------------------------------------

def run_baseline_deepsc(records: list[dict], dataset: str, snr_levels: list[float],
                        out_dir: Path, epochs: int = 80, max_len: int = 256):
    """Run DeepSC on specific dataset records."""
    from baseline.deepsc import (
        build_vocab_from_splits, train_deepsc, evaluate_deepsc, Vocabulary
    )
    import torch

    save_dir = ROOT_DIR / "baseline" / "checkpoints"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build vocab from all splits
    vocab = build_vocab_from_splits(min_freq=2)

    # Train on val set of this dataset
    val_path = SPLITS_DIR / f"{dataset}_val.jsonl"
    train_jsonl = save_dir / f"deepsc_train_{dataset}.jsonl"
    save_dir.mkdir(parents=True, exist_ok=True)

    # Copy val to training file
    import shutil
    shutil.copy(val_path, train_jsonl)

    from baseline.deepsc import train_deepsc
    model = train_deepsc(
        train_jsonl=train_jsonl,
        vocab=vocab,
        save_dir=save_dir,
        max_len=max_len,
        epochs=epochs,
        train_snr_db=10.0,
    )

    all_results = {}
    for snr in snr_levels:
        snr_key = f"{dataset}_snr_{int(snr)}dB"
        results = evaluate_deepsc(model, vocab, records, snr, max_len, device)
        all_results[snr_key] = results

        out_path = out_dir / f"deepsc_{snr_key}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        avg_rouge = np.mean([r["rouge_l"] for r in results])
        avg_cr = np.mean([r["compression_ratio"] for r in results])
        log.info(f"  DeepSC {snr_key}: ROUGE={avg_rouge:.4f}, CR={avg_cr:.2f}x")

    return all_results


def run_baseline_llm_sc(records: list[dict], dataset: str, snr_levels: list[float],
                        out_dir: Path):
    """Run LLM-SC on specific dataset records."""
    from baseline.llm_sc import load_api_config, create_client, evaluate_llm_sc

    cfg = load_api_config()
    client = create_client(cfg)
    model = cfg["model"]

    all_results = {}
    for snr in snr_levels:
        snr_key = f"{dataset}_snr_{int(snr)}dB"
        out_path = out_dir / f"llm_sc_{snr_key}.jsonl"

        # Check resume
        if out_path.exists():
            existing = load_records(out_path)
            if len(existing) >= len(records):
                log.info(f"  LLM-SC {snr_key}: already done ({len(existing)} records)")
                all_results[snr_key] = existing
                continue

        results = evaluate_llm_sc(records, snr, client, model)
        all_results[snr_key] = results

        with open(out_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        avg_rouge = np.mean([r["rouge_l"] for r in results])
        avg_cr = np.mean([r["compression_ratio"] for r in results])
        log.info(f"  LLM-SC {snr_key}: ROUGE={avg_rouge:.4f}, CR={avg_cr:.2f}x")

    return all_results


def run_baseline_kg_sc(records: list[dict], dataset: str, snr_levels: list[float],
                       out_dir: Path):
    """Run KG-SC on specific dataset records."""
    from baseline.kg_sc import evaluate_kg_sc

    all_results = {}
    for snr in snr_levels:
        snr_key = f"{dataset}_snr_{int(snr)}dB"
        results = evaluate_kg_sc(records, snr)
        all_results[snr_key] = results

        out_path = out_dir / f"kg_sc_{snr_key}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        avg_rouge = np.mean([r["rouge_l"] for r in results])
        avg_cr = np.mean([r["compression_ratio"] for r in results])
        log.info(f"  KG-SC {snr_key}: ROUGE={avg_rouge:.4f}, CR={avg_cr:.2f}x")

    return all_results


def run_baseline_scharq(records: list[dict], dataset: str, snr_levels: list[float],
                        out_dir: Path, epochs: int = 60, sent_max_len: int = 64):
    """Run SCHARQ on specific dataset records."""
    from baseline.scharq import (
        build_vocab_from_splits, train_scharq, evaluate_scharq
    )
    import torch

    save_dir = ROOT_DIR / "baseline" / "checkpoints"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab = build_vocab_from_splits(min_freq=2)

    # Train on val data
    val_path = SPLITS_DIR / f"{dataset}_val.jsonl"
    train_texts = [r["text"] for r in load_records(val_path)]

    model = train_scharq(
        train_texts=train_texts,
        vocab=vocab,
        save_dir=save_dir,
        sent_max_len=sent_max_len,
        epochs=epochs,
        train_snr_db=10.0,
    )

    all_results = {}
    for snr in snr_levels:
        snr_key = f"{dataset}_snr_{int(snr)}dB"
        results = evaluate_scharq(model, vocab, records, snr,
                                  sent_max_len=sent_max_len, device=device)
        all_results[snr_key] = results

        out_path = out_dir / f"scharq_{snr_key}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        avg_rouge = np.mean([r["rouge_l"] for r in results])
        avg_cr = np.mean([r["compression_ratio"] for r in results])
        log.info(f"  SCHARQ {snr_key}: ROUGE={avg_rouge:.4f}, CR={avg_cr:.2f}x")

    return all_results


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def compute_summary(all_data: dict, snr_levels: list[float]) -> list[dict]:
    """
    Compute summary table rows from all collected results.
    all_data: { "method_dataset_snr_XXdB": [result_dicts] }
    """
    rows = []

    methods_info = {
        "Ours (Decoder+Verifier)": {"prefix": "ours", "rouge_key": "decoded_final", "filter_reject": True},
        "Ours (Decoder-Only)": {"prefix": "ours", "rouge_key": "decoded_1", "filter_reject": False},
        "DeepSC": {"prefix": "deepsc", "rouge_key": "decoded_text", "filter_reject": False},
        "LLM-SC": {"prefix": "llm_sc", "rouge_key": "decoded_text", "filter_reject": False},
        "KG-SC": {"prefix": "kg_sc", "rouge_key": "decoded_text", "filter_reject": False},
        "SCHARQ": {"prefix": "scharq", "rouge_key": "decoded_text", "filter_reject": False},
    }

    for method_name, info in methods_info.items():
        for dataset in DATASETS:
            for snr in snr_levels:
                key = f"{info['prefix']}_{dataset}_snr_{int(snr)}dB"
                results = all_data.get(key, [])
                if not results:
                    continue

                # Compute ROUGE-L
                rouge_scores = []
                cr_values = []
                for r in results:
                    orig = r.get("original_text", "")
                    if info["prefix"] == "ours":
                        if info["filter_reject"] and r.get("action") == "reject":
                            continue
                        decoded = r.get(info["rouge_key"], "")
                        if not orig:
                            # Try to get from record
                            continue
                    else:
                        decoded = r.get(info["rouge_key"], "")

                    if orig and decoded:
                        rouge_scores.append(rouge_l(orig, decoded))

                    cr = r.get("compression_ratio", 0)
                    if cr > 0:
                        cr_values.append(cr)

                avg_rouge = np.mean(rouge_scores) if rouge_scores else 0.0
                avg_cr = np.mean(cr_values) if cr_values else 0.0

                rows.append({
                    "Method": method_name,
                    "Dataset": dataset,
                    "SNR_dB": int(snr),
                    "ROUGE_L": round(float(avg_rouge), 4),
                    "Compression_Ratio": round(float(avg_cr), 2),
                    "N_Records": len(rouge_scores),
                })

    return rows


def print_summary_table(rows: list[dict], snr_levels: list[float]):
    """Print formatted comparison table."""
    print("\n" + "=" * 120)
    print("实验结果汇总 (ROUGE-L %)")
    print("=" * 120)

    # Group by method
    methods = []
    seen = set()
    for r in rows:
        if r["Method"] not in seen:
            methods.append(r["Method"])
            seen.add(r["Method"])

    # Header
    snr_strs = [f"{int(s)}dB" for s in snr_levels]
    header = f"{'方法':<30}"
    for ds in DATASETS:
        for s in snr_strs:
            header += f" {ds[:4]}@{s:>5}"
    header += f"  {'压缩比':>8}"
    print(header)
    print("-" * 120)

    for method in methods:
        line = f"{method:<30}"
        cr_vals = []
        for ds in DATASETS:
            for snr in snr_levels:
                match = [r for r in rows if r["Method"] == method
                         and r["Dataset"] == ds and r["SNR_dB"] == int(snr)]
                if match:
                    line += f" {match[0]['ROUGE_L']*100:>9.2f}%"
                    if match[0]["Compression_Ratio"] > 0:
                        cr_vals.append(match[0]["Compression_Ratio"])
                else:
                    line += f" {'N/A':>10}"

        avg_cr = np.mean(cr_vals) if cr_vals else 0
        line += f"  {avg_cr:>7.2f}x"
        print(line)

    print("=" * 120)


def save_summary(rows: list[dict], out_dir: Path):
    """Save summary as CSV and JSON."""
    # CSV
    csv_path = out_dir / "results_summary.csv"
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        log.info(f"Summary CSV saved: {csv_path}")

    # JSON
    json_path = out_dir / "results_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    log.info(f"Summary JSON saved: {json_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Unified experiment runner")
    parser.add_argument("--n-records", type=int, default=50,
                        help="Records per dataset (default: 50)")
    parser.add_argument("--snr-levels", type=float, nargs="+", default=DEFAULT_SNRS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-ours", action="store_true",
                        help="Skip our method")
    parser.add_argument("--skip-baselines", action="store_true",
                        help="Skip all baselines")
    parser.add_argument("--baseline", type=str, default="all",
                        choices=["all", "deepsc", "llm_sc", "kg_sc", "scharq"],
                        help="Which baseline to run (default: all)")
    parser.add_argument("--deepsc-epochs", type=int, default=80)
    parser.add_argument("--scharq-epochs", type=int, default=60)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    out_dir = Path(args.output_dir) if args.output_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    snr_levels = sorted(args.snr_levels)
    all_data = {}

    for dataset in DATASETS:
        log.info(f"\n{'='*60}")
        log.info(f"Dataset: {dataset}")
        log.info(f"{'='*60}")

        test_records = load_dataset(dataset, "test", args.n_records, args.seed)
        if not test_records:
            continue
        log.info(f"Loaded {len(test_records)} test records from {dataset}")

        # --- Our method ---
        if not args.skip_ours:
            log.info(f"\n--- Running Ours (Decoder+Verifier) on {dataset} ---")
            ours_results = run_ours(test_records, dataset, snr_levels,
                                    args.seed, out_dir)
            all_data.update(ours_results)

        # --- Baselines ---
        if not args.skip_baselines:
            if args.baseline in ("deepsc", "all"):
                log.info(f"\n--- Running DeepSC on {dataset} ---")
                deepsc_results = run_baseline_deepsc(
                    test_records, dataset, snr_levels, out_dir,
                    epochs=args.deepsc_epochs)
                all_data.update(deepsc_results)

            if args.baseline in ("kg_sc", "all"):
                log.info(f"\n--- Running KG-SC on {dataset} ---")
                kg_results = run_baseline_kg_sc(
                    test_records, dataset, snr_levels, out_dir)
                all_data.update(kg_results)

            if args.baseline in ("scharq", "all"):
                log.info(f"\n--- Running SCHARQ on {dataset} ---")
                scharq_results = run_baseline_scharq(
                    test_records, dataset, snr_levels, out_dir,
                    epochs=args.scharq_epochs)
                all_data.update(scharq_results)

            if args.baseline in ("llm_sc", "all"):
                log.info(f"\n--- Running LLM-SC on {dataset} ---")
                llm_results = run_baseline_llm_sc(
                    test_records, dataset, snr_levels, out_dir)
                all_data.update(llm_results)

    # --- Summary ---
    log.info("\n\nComputing summary...")
    rows = compute_summary(all_data, snr_levels)
    if rows:
        print_summary_table(rows, snr_levels)
        save_summary(rows, out_dir)

    log.info("All experiments complete!")


if __name__ == "__main__":
    main()
