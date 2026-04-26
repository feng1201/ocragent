#!/bin/bash
# run_llm_sc.sh — 运行 LLM-SC baseline
#
# 使用方法：
#   nohup bash /root/OCR/run_llm_sc.sh > /root/OCR/output/llm_sc_log.txt 2>&1 &
#
# 预计耗时: ~7 小时 (192条 × 3 SNR)
# 结果位置: /root/OCR/output/experiments/llm_sc_*.jsonl
#

set -e
cd /root/OCR

echo "=========================================="
echo "LLM-SC Baseline 实验"
echo "开始时间: $(date)"
echo "=========================================="

python run_experiments.py \
    --skip-ours \
    --baseline llm_sc \
    --n-records 200 \
    --snr-levels 15 20 25

echo ""
echo "完成时间: $(date)"
echo "保存汇总结果..."
python collect_results.py --save

echo ""
echo "结果文件:"
echo "  详细: /root/OCR/output/experiments/llm_sc_*.jsonl"
echo "  汇总: /root/OCR/output/experiments/final_results.md"
ls -la /root/OCR/output/experiments/llm_sc_*.jsonl 2>/dev/null
