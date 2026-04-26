#!/bin/bash
# run_all_experiments.sh
# 一键运行所有实验（后台运行版本）
#
# 使用方法：
#   nohup bash /root/OCR/run_all_experiments.sh > /root/OCR/output/experiment_log.txt 2>&1 &
#
# 实验结果保存位置：
#   /root/OCR/output/experiments/          — 所有 JSONL 详细结果
#   /root/OCR/output/experiments/final_results.md  — 汇总对比表
#   /root/OCR/output/experiment_log.txt    — 运行日志
#

set -e
cd /root/OCR

echo "=========================================="
echo "实验开始时间: $(date)"
echo "=========================================="

# Step 1: 我们的方法 (Decoder+Verifier)
echo ""
echo "[Step 1/2] 运行我们的方法 (DeepSeek-OCR + GLM-4.7)..."
echo "预计耗时: ~10 小时 (192条 × 3 SNR)"
echo "开始时间: $(date)"
python run_experiments.py \
    --skip-baselines \
    --n-records 200 \
    --snr-levels 15 20 25 \
    --seed 42
echo "我们的方法完成时间: $(date)"

# 中间保存一次结果
echo ""
echo "保存中间结果..."
python collect_results.py --save

# Step 2: LLM-SC baseline
echo ""
echo "[Step 2/2] 运行 LLM-SC baseline..."
echo "预计耗时: ~7 小时 (192条 × 3 SNR)"
echo "开始时间: $(date)"
python run_experiments.py \
    --skip-ours \
    --baseline llm_sc \
    --n-records 200 \
    --snr-levels 15 20 25
echo "LLM-SC 完成时间: $(date)"

# 最终汇总
echo ""
echo "=========================================="
echo "所有实验完成！"
echo "完成时间: $(date)"
echo "=========================================="
echo ""
echo "生成最终结果表..."
python collect_results.py --save

echo ""
echo "结果文件位置:"
echo "  详细结果 (JSONL): /root/OCR/output/experiments/"
echo "  汇总表 (Markdown): /root/OCR/output/experiments/final_results.md"
echo "  汇总表 (CSV):      /root/OCR/output/experiments/results_summary.csv"
echo "  运行日志:          /root/OCR/output/experiment_log.txt"
echo ""
ls -la /root/OCR/output/experiments/*.jsonl | wc -l
echo "个 JSONL 结果文件"
