"""
run_all_baselines.py
--------------------
统一运行所有 baseline 方法，生成可对比的结果 JSONL 和汇总表。

Usage:
    python baseline/run_all_baselines.py --n-records 10 --snr-levels 15 20 25
    python baseline/run_all_baselines.py --method deepsc --n-records 10 --epochs 80
    python baseline/run_all_baselines.py --method llm_sc --n-records 5
    python baseline/run_all_baselines.py --method kg_sc --n-records 10
    python baseline/run_all_baselines.py --method scharq --n-records 10 --scharq-epochs 60
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from baseline.deepsc import run_deepsc_baseline
from baseline.llm_sc import run_llm_sc_baseline
from baseline.kg_sc import run_kg_sc_baseline
from baseline.scharq import run_scharq_baseline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def print_summary(all_results: dict[str, dict[float, list[dict]]]):
    """打印汇总对比表。"""
    print("\n" + "=" * 80)
    print("Baseline 对比汇总")
    print("=" * 80)

    # 收集所有 SNR 水平
    all_snrs = set()
    for method_results in all_results.values():
        all_snrs.update(method_results.keys())
    snr_list = sorted(all_snrs)

    # 表头
    snr_header = "".join(f"  SNR={int(s)}dB  " for s in snr_list)
    print(f"\n{'方法':<15} {'压缩比':<10} {snr_header}  {'(ROUGE-L)'}")
    print("-" * (35 + 14 * len(snr_list)))

    for method, method_results in all_results.items():
        # 收集各 SNR 下的平均指标
        rouge_strs = []
        cr_vals = []
        for snr in snr_list:
            results = method_results.get(snr, [])
            if results:
                avg_rouge = np.mean([r["rouge_l"] for r in results])
                avg_cr = np.mean([r["compression_ratio"] for r in results])
                rouge_strs.append(f"  {avg_rouge:.1%}      ")
                cr_vals.append(avg_cr)
            else:
                rouge_strs.append(f"  {'N/A':>8}    ")

        avg_cr = np.mean(cr_vals) if cr_vals else 0
        cr_str = f"{avg_cr:.2f}x"
        rouge_row = "".join(rouge_strs)
        print(f"{method:<15} {cr_str:<10} {rouge_row}")

    print("-" * (35 + 14 * len(snr_list)))
    print()


def save_summary_csv(all_results: dict[str, dict[float, list[dict]]], output_dir: Path):
    """保存 CSV 汇总表。"""
    import csv
    all_snrs = set()
    for mr in all_results.values():
        all_snrs.update(mr.keys())
    snr_list = sorted(all_snrs)

    csv_path = output_dir / "baseline_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["Method", "Compression_Ratio"] + [f"ROUGE-L_SNR{int(s)}dB" for s in snr_list]
        writer.writerow(header)

        for method, method_results in all_results.items():
            row = [method]
            cr_vals = []
            for snr in snr_list:
                results = method_results.get(snr, [])
                if results:
                    cr_vals.append(np.mean([r["compression_ratio"] for r in results]))
            row.append(f"{np.mean(cr_vals):.2f}" if cr_vals else "N/A")

            for snr in snr_list:
                results = method_results.get(snr, [])
                if results:
                    row.append(f"{np.mean([r['rouge_l'] for r in results]):.4f}")
                else:
                    row.append("N/A")
            writer.writerow(row)

    log.info(f"汇总表已保存: {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="运行所有 baseline 方法")
    parser.add_argument("--method", type=str,
                        choices=["deepsc", "llm_sc", "kg_sc", "scharq", "all"],
                        default="all",
                        help="运行哪个 baseline (默认: all)")
    parser.add_argument("--n-records", type=int, default=10, help="测试记录数")
    parser.add_argument("--snr-levels", type=float, nargs="+", default=[15, 20, 25],
                        help="SNR 等级列表 (dB)")
    parser.add_argument("--output-dir", type=str, default=None, help="输出目录")
    parser.add_argument("--epochs", type=int, default=80, help="DeepSC 训练轮数")
    parser.add_argument("--max-len", type=int, default=256, help="DeepSC 最大序列长度")
    parser.add_argument("--train-snr", type=float, default=10.0, help="DeepSC 训练 SNR (dB)")
    parser.add_argument("--sent-max-len", type=int, default=64, help="SCHARQ 句子最大长度")
    parser.add_argument("--scharq-epochs", type=int, default=60, help="SCHARQ 训练轮数")
    parser.add_argument("--max-harq-rounds", type=int, default=3, help="SCHARQ 最大 HARQ 重传次数")
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else ROOT_DIR / "output" / "baseline_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    if args.method in ("deepsc", "all"):
        log.info("\n" + "=" * 60)
        log.info("运行 Baseline A: DeepSC")
        log.info("=" * 60)
        deepsc_results = run_deepsc_baseline(
            n_records=args.n_records,
            snr_levels=args.snr_levels,
            output_dir=output_dir,
            max_len=args.max_len,
            epochs=args.epochs,
            train_snr_db=args.train_snr,
        )
        all_results["DeepSC"] = deepsc_results

    if args.method in ("llm_sc", "all"):
        log.info("\n" + "=" * 60)
        log.info("运行 Baseline B: LLM-SC")
        log.info("=" * 60)
        llm_sc_results = run_llm_sc_baseline(
            n_records=args.n_records,
            snr_levels=args.snr_levels,
            output_dir=output_dir,
        )
        all_results["LLM-SC"] = llm_sc_results

    if args.method in ("kg_sc", "all"):
        log.info("\n" + "=" * 60)
        log.info("运行 Baseline C: KG-SC")
        log.info("=" * 60)
        kg_sc_results = run_kg_sc_baseline(
            n_records=args.n_records,
            snr_levels=args.snr_levels,
            output_dir=output_dir,
        )
        all_results["KG-SC"] = kg_sc_results

    if args.method in ("scharq", "all"):
        log.info("\n" + "=" * 60)
        log.info("运行 Baseline D: SCHARQ")
        log.info("=" * 60)
        scharq_results = run_scharq_baseline(
            n_records=args.n_records,
            snr_levels=args.snr_levels,
            output_dir=output_dir,
            sent_max_len=args.sent_max_len,
            epochs=args.scharq_epochs,
            train_snr_db=args.train_snr,
            max_harq_rounds=args.max_harq_rounds,
        )
        all_results["SCHARQ"] = scharq_results

    # 汇总
    if all_results:
        print_summary(all_results)
        save_summary_csv(all_results, output_dir)


if __name__ == "__main__":
    main()
