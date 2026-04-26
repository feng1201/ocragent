"""
run_demo.py
-----------
Runs the Decoder+Verifier inference pipeline on a sample of test records,
across multiple SNR levels, and produces:
  - Per-record JSONL result files in output/demo_results/
  - Aggregated metrics JSON in output/demo_results/metrics.json
  - Summary table (PNG + CSV) in output/demo_tables/
  - Figures (acceptance rate, ROUGE-L, action distribution) in output/demo_figures/

Usage:
    python scripts/run_demo.py [--n-records N] [--snr-levels 10 20 30] [--dry-run]
"""

import argparse
import csv
import json
import logging
import random
import sys
import time
from pathlib import Path

import openai
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

ROOT_DIR   = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).parent
CFG_PATH   = ROOT_DIR / "dataset_builder" / "configs" / "llm_annotation_config.yaml"
SPLITS_DIR = ROOT_DIR / "dataset_builder" / "data" / "splits"
OUT_DIR    = ROOT_DIR / "output" / "demo_results"
TABLE_DIR  = ROOT_DIR / "output" / "demo_tables"
FIG_DIR    = ROOT_DIR / "output" / "demo_figures"
DEEPSEEK_MODEL_PATH = ROOT_DIR / "DeepSeek-OCR"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.inference_pipeline import DeepSeekDecoder, load_decoder, run_inference


# ── Metric helpers ─────────────────────────────────────────────────────────────

def _rouge_l(reference: str, hypothesis: str) -> float:
    """Compute ROUGE-L F1 score between two strings."""
    try:
        from rouge_score import rouge_scorer as _rs
        scorer = _rs.RougeScorer(["rougeL"], use_stemmer=False)
        score  = scorer.score(reference, hypothesis)
        return round(float(score["rougeL"].fmeasure), 4)
    except Exception:
        return _char_f1(reference, hypothesis)


def _char_f1(ref: str, hyp: str) -> float:
    """Character-level F1 as fallback metric."""
    ref_chars = set(ref.lower().split())
    hyp_chars = set(hyp.lower().split())
    if not ref_chars or not hyp_chars:
        return 0.0
    tp = len(ref_chars & hyp_chars)
    precision = tp / len(hyp_chars)
    recall    = tp / len(ref_chars)
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 4)


def _compute_metrics(results: list[dict]) -> dict:
    """Aggregate metrics over a list of result dicts.

    Key ablation comparison:
      decoder_only_rouge  = ROUGE(decoded_1, original)  — no verifier
      final_rouge         = ROUGE(decoded_final, original) — with verifier
      rouge_improvement   = final - decoder_only (positive = verifier helped)
    """
    if not results:
        return {}

    n = len(results)
    accepted   = [r for r in results if r["action"] != "reject"]
    rejected   = [r for r in results if r["action"] == "reject"]
    first_pass = [r for r in results if r["action"] == "accept_first"]
    recovered  = [r for r in results if r["action"] in ("accept_revised", "accept_redecoded")]

    # ── ROUGE: decoder-only baseline (decoded_1) for ALL records ──────────────
    decoder_only_rouge = [
        _rouge_l(r["original_text"], r.get("decoded_1", ""))
        for r in results
    ]
    # ── ROUGE: final output (with verifier polishing) for accepted records ────
    final_rouge = [
        _rouge_l(r["original_text"], r["decoded_final"])
        for r in accepted
    ]
    # ── ROUGE improvement on records that went through recovery ───────────────
    recovery_improvements = []
    for r in recovered:
        r1 = _rouge_l(r["original_text"], r.get("decoded_1", ""))
        rf = _rouge_l(r["original_text"], r["decoded_final"])
        recovery_improvements.append(rf - r1)

    # ── Verifier scores ───────────────────────────────────────────────────────
    verifier_scores_1 = [
        float(r["scores_1"].get("score", 0.0)) for r in results if r.get("scores_1")
    ]
    api_calls = [r.get("n_api_calls", 0) for r in results]

    # ── Compression ratio: text_tokens / visual_tokens ───────────────────────
    compression_ratios = [
        r["compression_ratio"] for r in results if r.get("compression_ratio")
    ]
    avg_text_tokens   = round(sum(r.get("text_tokens",  0) for r in results) / n, 1) if n else 0
    avg_visual_tokens = round(sum(r.get("render_tokens", 0) for r in results) / n, 1) if n else 0

    avg_decoder_only = round(sum(decoder_only_rouge) / len(decoder_only_rouge), 4) if decoder_only_rouge else 0.0
    avg_final        = round(sum(final_rouge)        / len(final_rouge),        4) if final_rouge        else 0.0

    return {
        "n_records":              n,
        # ── Compression ──────────────────────────────────────────────────────
        "avg_text_tokens":        avg_text_tokens,
        "avg_visual_tokens":      avg_visual_tokens,
        "avg_compression_ratio":  round(sum(compression_ratios) / len(compression_ratios), 2) if compression_ratios else 0.0,
        # ── Decoding accuracy (ROUGE-L ≈ 解码正确率) ────────────────────────
        "decode_accuracy_no_verifier":   avg_decoder_only,
        "decode_accuracy_with_verifier": avg_final,
        "accuracy_improvement":          round(avg_final - avg_decoder_only, 4),
        # ── Pipeline decisions ───────────────────────────────────────────────
        "acceptance_rate":        round(len(accepted)  / n, 4),
        "rejection_rate":         round(len(rejected)  / n, 4),
        "first_pass_rate":        round(len(first_pass) / n, 4),
        "recovery_rate":          round(len(recovered) / n, 4),
        # Recovery-specific improvement (only for records that needed recovery)
        "avg_recovery_improvement": round(sum(recovery_improvements) / len(recovery_improvements), 4)
                                    if recovery_improvements else None,
        "avg_verifier_score":     round(sum(verifier_scores_1) / len(verifier_scores_1), 4) if verifier_scores_1 else 0.0,
        "avg_api_calls":          round(sum(api_calls) / len(api_calls), 2) if api_calls else 0.0,
        "action_counts": {
            "accept_first":    len(first_pass),
            "accept_revised":  len([r for r in results if r["action"] == "accept_revised"]),
            "accept_redecoded": len([r for r in results if r["action"] == "accept_redecoded"]),
            "reject":          len(rejected),
        },
    }


# ── Data loading ───────────────────────────────────────────────────────────────

def load_test_records(n_records: int, seed: int) -> list[dict]:
    """Load a stratified sample from both dailymail and arxiv test splits."""
    records = []
    for src in ("dailymail", "arxiv"):
        path = SPLITS_DIR / f"{src}_test.jsonl"
        if not path.exists():
            log.warning("Test file not found: %s", path)
            continue
        with open(path, encoding="utf-8") as f:
            src_records = [json.loads(l) for l in f]
        rng = random.Random(seed)
        rng.shuffle(src_records)
        n_take = max(1, n_records // 2)
        records.extend(src_records[:n_take])
    return records


# ── Output helpers ─────────────────────────────────────────────────────────────

def save_jsonl(results: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in results:
            # Exclude large text from JSONL to keep files manageable
            row = {k: v for k, v in r.items() if k != "original_text"}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_metrics(all_metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)
    log.info("Metrics saved → %s", path)


def save_csv_table(all_metrics: dict, snr_levels: list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for snr in snr_levels:
        m = all_metrics.get(str(snr), {})
        rows.append({
            "SNR (dB)":                    snr,
            "Text Tokens":                 m.get("avg_text_tokens", 0),
            "Visual Tokens":               m.get("avg_visual_tokens", 0),
            "Compression Ratio":           m.get("avg_compression_ratio", 0.0),
            "Decode Accuracy (no verifier)":  m.get("decode_accuracy_no_verifier", 0.0),
            "Decode Accuracy (with verifier)": m.get("decode_accuracy_with_verifier", 0.0),
            "Accuracy Improvement":        m.get("accuracy_improvement", 0.0),
            "Acceptance (%)":              round(m.get("acceptance_rate", 0) * 100, 1),
            "Recovery (%)":                round(m.get("recovery_rate",   0) * 100, 1),
            "Verifier Score":              m.get("avg_verifier_score", 0.0),
            "Avg API calls":               m.get("avg_api_calls", 0.0),
        })
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    log.info("CSV table saved → %s", path)


def save_figures(all_metrics: dict, snr_levels: list, fig_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError:
        log.warning("matplotlib not available; skipping figure generation.")
        return

    fig_dir.mkdir(parents=True, exist_ok=True)
    snr_x    = sorted(snr_levels)
    acc_y    = [all_metrics.get(str(s), {}).get("acceptance_rate",    0) * 100 for s in snr_x]
    rouge_y  = [all_metrics.get(str(s), {}).get("avg_rouge_final",    0)       for s in snr_x]
    vscore_y = [all_metrics.get(str(s), {}).get("avg_verifier_score", 0)       for s in snr_x]

    # Figure 1: Acceptance rate vs SNR
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(snr_x, acc_y, "o-", color="#2c7bb6", linewidth=2, markersize=8, label="Acceptance rate")
    ax.set_xlabel("Channel SNR (dB)", fontsize=12)
    ax.set_ylabel("Acceptance Rate (%)", fontsize=12)
    ax.set_title("Acceptance Rate vs Channel SNR", fontsize=13)
    ax.set_ylim(-5, 105)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_acceptance_vs_snr.png", dpi=150)
    plt.close(fig)

    # Figure 2: Ablation — decoder-only vs with-verifier ROUGE-L
    dec_only_y = [all_metrics.get(str(s), {}).get("avg_rouge_decoder_only", 0) for s in snr_x]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(snr_x, dec_only_y, "s--", color="#d7191c", linewidth=2, markersize=8,
            label="Decoder only (no verifier)")
    ax.plot(snr_x, rouge_y,    "o-",  color="#2c7bb6", linewidth=2, markersize=8,
            label="Decoder + Verifier")
    ax.set_xlabel("Channel SNR (dB)", fontsize=12)
    ax.set_ylabel("ROUGE-L (F1)", fontsize=12)
    ax.set_title("Verifier Ablation: ROUGE-L vs Channel SNR", fontsize=13)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_ablation_rouge_vs_snr.png", dpi=150)
    plt.close(fig)

    # Figure 3: Stacked bar — action distribution per SNR
    actions    = ["accept_first", "accept_revised", "reject"]
    bar_colors = ["#1a9641", "#fdae61", "#d7191c"]
    bar_labels = ["Accept (first-pass)", "Accept (recovered)", "Reject"]

    n_recs_per_snr = all_metrics.get(str(snr_x[0]), {}).get("n_records", 1)
    data = {a: [] for a in actions}
    for s in snr_x:
        ac = all_metrics.get(str(s), {}).get("action_counts", {})
        for a in actions:
            data[a].append(ac.get(a, 0) / max(1, n_recs_per_snr) * 100)

    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = [0] * len(snr_x)
    for a, color, label in zip(actions, bar_colors, bar_labels):
        vals = data[a]
        ax.bar([str(s) for s in snr_x], vals, bottom=bottom, color=color, label=label)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xlabel("Channel SNR (dB)", fontsize=12)
    ax.set_ylabel("Proportion (%)", fontsize=12)
    ax.set_title("Action Distribution per SNR Level", fontsize=13)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_action_distribution.png", dpi=150)
    plt.close(fig)

    log.info("Figures saved → %s", fig_dir)


# ── Main ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Run Decoder+Verifier demo on test dataset.")
    parser.add_argument("--n-records",  type=int,   default=10,
                        help="Records to sample per source per SNR (default: 10)")
    parser.add_argument("--snr-levels", type=float, nargs="+", default=[10, 20, 30],
                        help="SNR levels in dB (default: 10 20 30)")
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--dry-run",    action="store_true",
                        help="Skip API calls; use dummy results for testing.")
    parser.add_argument("--resume",     action="store_true",
                        help="Skip records already saved in output/demo_results/.")
    parser.add_argument("--model-path", default=str(DEEPSEEK_MODEL_PATH),
                        help="Path to local DeepSeek-OCR model directory.")
    return parser.parse_args()


def _dummy_result(record: dict, snr_db: float) -> dict:
    """Return a plausible-looking dummy result (for --dry-run)."""
    import random as _r
    score = max(0.1, min(1.0, 0.4 + snr_db / 50 + _r.gauss(0, 0.1)))
    accept = score >= 0.65
    action = "accept_first" if accept else ("accept_revised" if score > 0.4 else "reject")
    return {
        "record_id":     record.get("id", ""),
        "source":        record.get("source", ""),
        "original_text": record.get("text", ""),
        "snr_db":        snr_db,
        "channel_params": {"snr_db": snr_db},
        "action":        action,
        "decoded_final": record.get("text", "")[:200] if accept else "",
        "scores_1":      {"accept": accept, "score": round(score, 3), "consistency_score": round(score, 3),
                          "completeness_score": round(score - 0.05, 3), "faithfulness_score": round(score + 0.03, 3),
                          "readability_score": round(score + 0.01, 3), "error_tags": [], "revision_advice": [], "reason": "dummy"},
        "scores_2":      None,
        "n_api_calls":   2,
        "render_tokens": 1200,
    }


def main():
    args = parse_args()

    # Load LLM config (used for the Verifier Agent / GPT-4-turbo)
    with open(CFG_PATH) as f:
        ann_cfg = yaml.safe_load(f)
    llm_cfg = ann_cfg["llm"]

    pipeline_cfg = {
        # Verifier Agent (GPT-4-turbo via OpenAI-compatible API)
        "verifier_model":   llm_cfg["model"],
        "max_tokens":       512,
        "temperature":      0.0,
        "retries":          ann_cfg["rate_limit"]["retry_attempts"],
        "retry_delay":      ann_cfg["rate_limit"]["retry_delay"],
        "accept_threshold": 0.65,
        "reject_threshold": 0.40,
        # Text rendering settings
        "render": {
            "paper_size":   "a4_portrait",
            "font_size":    20,
            "margin":       30,
            "line_spacing": 6,
            "page_dpi":     200,
            "align":        "justify",
        },
    }

    # Verifier Agent client (GPT-4-turbo)
    verifier_client = openai.OpenAI(
        api_key=llm_cfg["api_key"],
        base_url=llm_cfg["base_url"],
    )

    snr_levels = sorted(args.snr_levels)
    records    = load_test_records(args.n_records, args.seed)
    log.info("Loaded %d test records.  SNR levels: %s", len(records), snr_levels)

    # Load DeepSeek-OCR Decoder Agent (once, shared across all records)
    decoder = None
    if not args.dry_run:
        decoder = load_decoder({
            "model_path":     args.model_path,
            "prompt":         "<image>\n<|grounding|>Convert the document to markdown.",
            "base_size":      640,
            "image_size":     640,
            "crop_mode":      True,
            "max_new_tokens": 1024,
            "temperature":    0.0,
        })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, list[dict]] = {str(snr): [] for snr in snr_levels}

    # Resume: load already-saved results
    if args.resume:
        for snr in snr_levels:
            snr_file = OUT_DIR / f"snr_{int(snr):02d}dB.jsonl"
            if snr_file.exists():
                with open(snr_file, encoding="utf-8") as f:
                    for line in f:
                        r = json.loads(line)
                        r.setdefault("original_text", "")  # not stored in JSONL
                        all_results[str(snr)].append(r)
                log.info("Resumed %d records for SNR=%d dB", len(all_results[str(snr)]), snr)

    total_runs = len(records) * len(snr_levels)
    completed  = sum(len(v) for v in all_results.values())
    log.info("Total runs planned: %d  (already completed: %d)", total_runs, completed)

    # Rate-limit applies only to Verifier (GPT-4-turbo) API calls
    rpm_delay = 60.0 / ann_cfg["rate_limit"].get("requests_per_minute", 15)

    for snr in snr_levels:
        snr_key  = str(snr)
        snr_file = OUT_DIR / f"snr_{int(snr):02d}dB.jsonl"
        done_ids = {r["record_id"] for r in all_results[snr_key]}

        with open(snr_file, "a", encoding="utf-8") as fout:
            for i, record in enumerate(records):
                if record.get("id") in done_ids:
                    log.info("[SNR=%s dB] Skip (done): %s", snr, record.get("id"))
                    continue

                log.info("[SNR=%s dB] Processing record %d/%d: %s (%s)",
                         snr, i + 1, len(records), record.get("id"), record.get("source"))

                t0 = time.time()
                if args.dry_run:
                    result = _dummy_result(record, snr)
                else:
                    result = run_inference(
                        record=record,
                        snr_db=snr,
                        decoder=decoder,
                        verifier_client=verifier_client,
                        cfg=pipeline_cfg,
                        record_seed=args.seed + i,
                    )
                elapsed = time.time() - t0

                log.info("  → action=%-18s  verifier_score=%.3f  rouge=%.3f  (%.1fs)",
                         result["action"],
                         float((result.get("scores_1") or {}).get("score", 0)),
                         _rouge_l(record.get("text", ""), result.get("decoded_final", "")),
                         elapsed)

                all_results[snr_key].append(result)
                # Write incrementally (resumable)
                row = {k: v for k, v in result.items() if k != "original_text"}
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()

                # Rate limit: respect RPM
                calls = result.get("n_api_calls", 2)
                sleep_t = max(0, rpm_delay * calls - elapsed)
                if sleep_t > 0:
                    time.sleep(sleep_t)

    # ── Compute and save metrics ───────────────────────────────────────────────
    all_metrics = {}
    for snr in snr_levels:
        snr_key = str(snr)
        results = all_results[snr_key]
        # Re-attach original text for ROUGE computation if needed
        # (they were attached during the run)
        all_metrics[snr_key] = _compute_metrics(results)
        log.info("SNR=%s dB: %s", snr, json.dumps(all_metrics[snr_key], indent=None))

    save_metrics(all_metrics, OUT_DIR / "metrics.json")
    save_csv_table(all_metrics, snr_levels, TABLE_DIR / "results_table.csv")
    save_figures(all_metrics, snr_levels, FIG_DIR)

    # Print summary table
    print("\n" + "=" * 110)
    print(f"{'SNR':>6}  {'TxtTok':>7}  {'VisTok':>7}  {'压缩比':>7}  "
          f"{'解码正确率':>10}  {'+验证后':>10}  {'接受率':>7}  {'恢复率':>7}  {'V-Score':>8}")
    print("-" * 110)
    for snr in snr_levels:
        m = all_metrics[str(snr)]
        print(f"{snr:>6.0f}  "
              f"{m.get('avg_text_tokens',0):>7.0f}  "
              f"{m.get('avg_visual_tokens',0):>7.0f}  "
              f"{m.get('avg_compression_ratio',0):>6.1f}x  "
              f"{m.get('decode_accuracy_no_verifier',0)*100:>9.2f}%  "
              f"{m.get('decode_accuracy_with_verifier',0)*100:>9.2f}%  "
              f"{m.get('acceptance_rate',0)*100:>6.1f}%  "
              f"{m.get('recovery_rate',0)*100:>6.1f}%  "
              f"{m.get('avg_verifier_score',0):>8.4f}")
    print("=" * 110)
    print("压缩比 = 文本token数 / 视觉token数 (越大越好)  |  解码正确率 = ROUGE-L F1 (越高越好)")
    log.info("Demo complete.  Results in %s", OUT_DIR)


if __name__ == "__main__":
    main()
