#!/bin/bash
# run_ours.sh — 运行我们的方法消融实验 (Decoder-Only vs Decoder+Verifier)
#
# 使用方法：
#   nohup bash /root/OCR/run_ours.sh > /root/OCR/output/ours_log.txt 2>&1 &
#
# 查看进度：
#   tail -f /root/OCR/output/ours_log.txt
#   grep "PROGRESS\|SUMMARY" /root/OCR/output/ours_log.txt
#
# 预计耗时: ~10 小时 (192条 × 3 SNR × ~100s/条)
# 结果位置: /root/OCR/output/experiments/ours_*.jsonl
# 支持断点续传: 重新运行会跳过已完成的记录
#

set -e
cd /root/OCR

echo "=========================================="
echo "消融实验: Decoder-Only vs Decoder+Verifier"
echo "开始时间: $(date)"
echo "=========================================="

python run_ablation.py --dataset both --snr 15 20 25

echo ""
echo "完成时间: $(date)"
echo "=========================================="

echo "生成汇总表..."
python collect_results.py --save

echo ""
echo "结果文件:"
ls -la /root/OCR/output/experiments/ours_*.jsonl 2>/dev/null
echo ""
echo "汇总表: /root/OCR/output/experiments/final_results.md"
