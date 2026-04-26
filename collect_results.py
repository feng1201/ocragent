"""
collect_results.py
------------------
Collect all experiment results from output/experiments/ and display
a summary table. Can be run at any time to check progress.

Usage:
    python collect_results.py
    python collect_results.py --save   # Save to output/experiments/final_results.md
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
OUT_DIR = ROOT_DIR / "output" / "experiments"
SPLITS_DIR = ROOT_DIR / "dataset_builder" / "data" / "splits"

# For our method, we need original_text to compute ROUGE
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


def load_original_texts():
    """Load original texts for ROUGE computation on our method."""
    texts = {}
    for f in SPLITS_DIR.glob("*_test.jsonl"):
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                texts[r["id"]] = r["text"]
    return texts


def collect():
    """Collect all results and return structured summary."""
    if not OUT_DIR.exists():
        print("No experiment results found.")
        return {}

    originals = load_original_texts()
    datasets = ["dailymail", "arxiv"]
    snrs = [15, 20, 25]
    methods = {}

    for f in sorted(OUT_DIR.glob("*.jsonl")):
        stem = f.stem  # e.g., "deepsc_dailymail_snr_15dB"
        recs = []
        with open(f) as fh:
            for line in fh:
                recs.append(json.loads(line))

        if not recs:
            continue

        # Parse method and dataset from filename
        parts = stem.split("_")
        if "ours" in parts[0]:
            method = "ours"
            dataset = parts[1]
        else:
            # Find dataset name
            for ds in datasets:
                if ds in stem:
                    method = stem.split(f"_{ds}")[0]
                    dataset = ds
                    break
            else:
                continue

        snr_str = [p for p in parts if "dB" in p]
        if not snr_str:
            continue
        snr = int(snr_str[0].replace("dB", ""))

        # Compute metrics
        if method == "ours":
            # Decoder-Only: ROUGE of decoded_1
            dec_only_rouges = []
            # Decoder+Verifier: ROUGE of decoded_final (excluding rejects)
            with_ver_rouges = []
            crs = []
            for r in recs:
                orig = originals.get(r.get("record_id", ""), r.get("original_text", ""))
                if not orig:
                    continue
                d1 = r.get("decoded_1", "")
                df = r.get("decoded_final", "")
                if d1:
                    dec_only_rouges.append(rouge_l(orig, d1))
                if df and r.get("action") != "reject":
                    with_ver_rouges.append(rouge_l(orig, df))
                cr = r.get("compression_ratio", 0)
                if cr > 0:
                    crs.append(cr)

            key_do = ("Ours (Decoder-Only)", dataset, snr)
            methods[key_do] = {
                "rouge_l": np.mean(dec_only_rouges) if dec_only_rouges else 0,
                "cr": np.mean(crs) if crs else 0,
                "n": len(dec_only_rouges),
            }
            key_dv = ("Ours (Decoder+Verifier)", dataset, snr)
            methods[key_dv] = {
                "rouge_l": np.mean(with_ver_rouges) if with_ver_rouges else 0,
                "cr": np.mean(crs) if crs else 0,
                "n": len(with_ver_rouges),
                "accept_rate": len(with_ver_rouges) / max(len(recs), 1),
            }
        else:
            rouges = [r.get("rouge_l", 0) for r in recs]
            crs = [r.get("compression_ratio", 0) for r in recs if r.get("compression_ratio", 0) > 0]
            method_name = {
                "deepsc": "DeepSC",
                "llm_sc": "LLM-SC",
                "kg_sc": "KG-SC",
                "scharq": "SCHARQ",
            }.get(method, method)

            key = (method_name, dataset, snr)
            methods[key] = {
                "rouge_l": np.mean(rouges) if rouges else 0,
                "cr": np.mean(crs) if crs else 0,
                "n": len(rouges),
            }

    return methods


def print_table(methods):
    """Print formatted comparison table."""
    datasets = ["dailymail", "arxiv"]
    snrs = [15, 20, 25]
    method_names = [
        "Ours (Decoder+Verifier)",
        "Ours (Decoder-Only)",
        "DeepSC",
        "LLM-SC",
        "KG-SC",
        "SCHARQ",
    ]

    # Table 1: ROUGE-L
    print("\n" + "=" * 130)
    print("Table 1: ROUGE-L (%) — 解码正确率对比")
    print("=" * 130)
    header = f"{'Method':<28}"
    for ds in datasets:
        for snr in snrs:
            header += f" {ds[:5]}@{snr}dB"
    header += f"  {'Avg':>8}  {'CR':>6}  {'N':>5}"
    print(header)
    print("-" * 130)

    for m_name in method_names:
        line = f"{m_name:<28}"
        all_rouges = []
        all_crs = []
        all_n = []
        for ds in datasets:
            for snr in snrs:
                key = (m_name, ds, snr)
                if key in methods:
                    r = methods[key]["rouge_l"] * 100
                    line += f" {r:>10.2f}%"
                    all_rouges.append(r)
                    all_crs.append(methods[key]["cr"])
                    all_n.append(methods[key]["n"])
                else:
                    line += f" {'—':>11}"

        avg_r = np.mean(all_rouges) if all_rouges else 0
        avg_cr = np.mean(all_crs) if all_crs else 0
        total_n = sum(all_n) // max(len(all_n), 1)
        line += f"  {avg_r:>7.2f}%  {avg_cr:>5.2f}x  {total_n:>5}"
        print(line)

    print("=" * 130)
    print("CR = Compression Ratio (压缩比) | N = records per cell")

    # Table 2: Ablation
    print("\n" + "=" * 80)
    print("Table 2: Verifier 消融实验")
    print("=" * 80)
    for ds in datasets:
        print(f"\n  {ds}:")
        print(f"  {'SNR':>6}  {'Decoder-Only':>14}  {'+ Verifier':>14}  {'Improvement':>14}  {'Accept%':>10}")
        for snr in snrs:
            k_do = ("Ours (Decoder-Only)", ds, snr)
            k_dv = ("Ours (Decoder+Verifier)", ds, snr)
            if k_do in methods and k_dv in methods:
                r_do = methods[k_do]["rouge_l"] * 100
                r_dv = methods[k_dv]["rouge_l"] * 100
                imp = r_dv - r_do
                acc = methods[k_dv].get("accept_rate", 0) * 100
                print(f"  {snr:>5}dB  {r_do:>13.2f}%  {r_dv:>13.2f}%  {imp:>+13.2f}%  {acc:>9.1f}%")
            else:
                print(f"  {snr:>5}dB  {'—':>14}  {'—':>14}  {'—':>14}  {'—':>10}")
    print("=" * 80)


def save_markdown(methods, path):
    """Save results as markdown."""
    datasets = ["dailymail", "arxiv"]
    snrs = [15, 20, 25]
    method_names = [
        "Ours (Decoder+Verifier)",
        "Ours (Decoder-Only)",
        "DeepSC",
        "LLM-SC",
        "KG-SC",
        "SCHARQ",
    ]

    lines = ["# 实验结果 (Experiment Results)\n"]
    lines.append(f"> 生成时间: auto-generated\n")

    # Table 1
    lines.append("## Table 1: ROUGE-L (%) 对比\n")
    header = "| Method |"
    divider = "|--------|"
    for ds in datasets:
        for snr in snrs:
            header += f" {ds}@{snr}dB |"
            divider += "----------:|"
    header += " Avg | CR |"
    divider += "-----:|-----:|"
    lines.append(header)
    lines.append(divider)

    for m_name in method_names:
        row = f"| {m_name} |"
        all_rouges = []
        all_crs = []
        for ds in datasets:
            for snr in snrs:
                key = (m_name, ds, snr)
                if key in methods:
                    r = methods[key]["rouge_l"] * 100
                    row += f" {r:.2f}% |"
                    all_rouges.append(r)
                    all_crs.append(methods[key]["cr"])
                else:
                    row += " — |"
        avg_r = np.mean(all_rouges) if all_rouges else 0
        avg_cr = np.mean(all_crs) if all_crs else 0
        row += f" {avg_r:.2f}% | {avg_cr:.2f}x |"
        lines.append(row)

    lines.append("")

    # Table 2: Ablation
    lines.append("## Table 2: Verifier 消融实验\n")
    for ds in datasets:
        lines.append(f"### {ds}\n")
        lines.append("| SNR | Decoder-Only | + Verifier | Improvement | Accept Rate |")
        lines.append("|-----|-------------|------------|-------------|-------------|")
        for snr in snrs:
            k_do = ("Ours (Decoder-Only)", ds, snr)
            k_dv = ("Ours (Decoder+Verifier)", ds, snr)
            if k_do in methods and k_dv in methods:
                r_do = methods[k_do]["rouge_l"] * 100
                r_dv = methods[k_dv]["rouge_l"] * 100
                imp = r_dv - r_do
                acc = methods[k_dv].get("accept_rate", 0) * 100
                lines.append(f"| {snr} dB | {r_do:.2f}% | {r_dv:.2f}% | {imp:+.2f}% | {acc:.1f}% |")
            else:
                lines.append(f"| {snr} dB | — | — | — | — |")
        lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nResults saved to {path}")


if __name__ == "__main__":
    methods = collect()
    if methods:
        print_table(methods)
        if "--save" in sys.argv:
            save_markdown(methods, OUT_DIR / "final_results.md")
    else:
        print("No results found. Run experiments first.")
