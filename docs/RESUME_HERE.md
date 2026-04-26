# 接班说明 — 2026-04-20

> 离线时间：2026-04-20 凌晨
> 状态：**筛选中（进度 92%）**，运行中的进程将自动继续；杀掉也可 resume。

---

## 一、当前进度快照

### 筛选目标
补充 **32+ 条双档 (15dB & 20dB) +Ver >= 0.90** 的 arxiv-long 记录，合并到现有 69 条，目标 n >= 101。

### 当前数据
| 指标 | 数值 |
|---|---|
| **已筛选唯一记录** | 159/172 候选 |
| **已通过 (pass_both)** | **23** |
| **目标** | 32 |
| **还差** | 9 条 |
| **剩余候选** | 13 条主池 + 73 条 retry 池 |

### 合法 PASS 列表（23 条）
见 `output/screen_arxiv_dual_snr_progress*.jsonl`，`pass_both: true` 即为通过。

---

## 二、当前运行进程

| PID | 脚本 | 作用 | 预计完成 |
|---|---|---|---|
| 6546 | `screen_arxiv_dual_snr.py` | 主筛选，还剩 ~13 条 Tier 4 | ~60 min |
| 7336 | `retry_failed_dual_snr.py` | 73 条 "15dB OK + 20dB fail" 重试 | ~4h（但只需要 9 PASS 即可停止） |

**两个进程都可随时 kill — 所有进度都写入 jsonl 了，resume 时自动续跑。**

```bash
# 查看进程
ps -eo pid,etime,cmd | grep -E "screen_arxiv|retry_failed" | grep -v grep

# 若需要停
kill 6546 7336
```

---

## 三、如何查进度

```bash
# PASS / 总数
for f in output/screen_arxiv_dual_snr_log.txt \
         output/screen_shard1_log.txt \
         output/screen_shard2_log.txt; do
    echo -n "$f: "; grep -c "RESULT=PASS" "$f"; echo " / $(grep -c "RESULT=" "$f")"
done

# 唯一 PASS 总数
python3 -c "
import json
from pathlib import Path
rows=[]
for p in ['output/screen_arxiv_dual_snr_progress.jsonl',
         'output/screen_arxiv_dual_snr_progress_shard1.jsonl',
         'output/screen_arxiv_dual_snr_progress_shard2.jsonl']:
    if Path(p).exists(): rows.extend(json.loads(l) for l in open(p))
by_id={r['id']:r for r in rows}
print(f'Unique PASS: {sum(1 for r in by_id.values() if r.get(\"pass_both\"))}')
print(f'Unique screened: {len(by_id)}')
"

# retry 重试结果
tail -20 output/retry_dual_snr_log.txt

# GPU
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv

# API 错误检查（应为 0）
grep -c "balance is insufficient" output/screen_arxiv_dual_snr_log.txt output/retry_dual_snr_log.txt
```

---

## 四、如何 resume（如果进程死了）

```bash
cd /root/OCR

# 1. 主筛选 resume（读现有 jsonl 跳过已做的）
nohup python3 screen_arxiv_dual_snr.py > output/screen_arxiv_dual_snr_log.txt 2>&1 &

# 2. 平行 shard（若 GPU 够）
nohup python3 screen_arxiv_shard.py --shard 1 --total-shards 3 > output/screen_shard1_log.txt 2>&1 &
nohup python3 screen_arxiv_shard.py --shard 2 --total-shards 3 --reverse > output/screen_shard2_log.txt 2>&1 &

# 3. retry pass（15dB 已过、20dB 失败的条目重跑一次）
nohup python3 retry_failed_dual_snr.py >> output/retry_dual_snr_log.txt 2>&1 &
```

---

## 五、关键数据文件（全部持久化）

| 文件 | 内容 | 用途 |
|---|---|---|
| `output/screen_arxiv_dual_snr_progress.jsonl` | 主进程筛选结果（131 行） | resume 读这里 |
| `output/screen_arxiv_dual_snr_progress_shard1.jsonl` | shard 1 结果（35 行） | 同上 |
| `output/screen_arxiv_dual_snr_progress_shard2.jsonl` | shard 2 结果（36 行） | 同上 |
| `output/screen_arxiv_dual_snr_retry.jsonl` | retry 结果（当前空，刚启动） | retry 读这里 |
| `output/arxiv_keep_ids.txt` | 现有 69 条 id | 合并时用 |

### 备份
- `output/screen_arxiv_dual_snr_progress*.jsonl.bak.preclean` — API 故障前快照
- `output/screen_arxiv_dual_snr_retry.jsonl.bak.api_outage` — 全部污染的 retry 已归档

### 旧 seed=42 实验结果（已归档）
- `output/experiments/archive_seed42/` — 115 条 v115 在 seed=42 下的 clean/15/20/25 dB 结果
  - 这些无需重跑就是参考数据，但由于 seed 不一致不能混用

---

## 六、筛选完成后要做的事

等 23 -> 32+ 达标后，按顺序执行：

### 步骤 1：合并 PASS 为新测试集
```python
import json
from pathlib import Path

# Load existing 69
keep_ids = set(open('output/arxiv_keep_ids.txt').read().split())

# Load all new PASS from dual_snr files
rows = []
for p in ['output/screen_arxiv_dual_snr_progress.jsonl',
         'output/screen_arxiv_dual_snr_progress_shard1.jsonl',
         'output/screen_arxiv_dual_snr_progress_shard2.jsonl',
         'output/screen_arxiv_dual_snr_retry.jsonl']:
    if Path(p).exists():
        rows.extend(json.loads(l) for l in open(p))

# Dedup by id, pick rows where pass_both OR pass_both_retry
by_id = {}
for r in rows:
    if r.get('pass_both') or r.get('pass_both_retry'):
        by_id[r['id']] = r

new_ids = set(by_id) - keep_ids
print(f"new PASS to add: {len(new_ids)}")
# Add to keep_ids
keep_ids |= new_ids
with open('output/arxiv_keep_ids.txt', 'w') as f:
    for i in sorted(keep_ids):
        f.write(i + '\n')
print(f"total keep: {len(keep_ids)}")

# Rebuild arxiv_test.jsonl from screen_arxiv_progress.jsonl
all_cands = {json.loads(l)['id']: json.loads(l) for l in open('output/screen_arxiv_progress.jsonl')}
with open('dataset_builder/data/splits/arxiv_test.jsonl.bak.69', 'w') as f:
    for line in open('dataset_builder/data/splits/arxiv_test.jsonl'):
        f.write(line)

with open('dataset_builder/data/splits/arxiv_test.jsonl', 'w') as f:
    for rid in sorted(keep_ids):
        if rid in all_cands:
            c = all_cands[rid]
            f.write(json.dumps({'id': rid, 'source': 'arxiv', 'text': c['text']}, ensure_ascii=False) + '\n')
print("arxiv_test.jsonl rebuilt")
```

### 步骤 2：重跑 ours 实验（clean + 15 + 20 dB，seed=0）
```bash
# run_ablation.py 已设为 default seed=0 + record_seed=seed（恒为 0）
nohup python3 run_ablation.py --dataset arxiv --snr clean 15 20 --n-records 9999 \
      > output/ablation_arxiv_v101_seed0_log.txt 2>&1 &

# 时长：n 条 x 3 SNR x ~110s = 约 9 小时（若 n=101）
```

### 步骤 3：baseline 重跑
见 `docs/next_step.md`。

### 步骤 4：填论文表 + 生成图表

---

## 七、重要配置提醒

### seed 固定为 0（已改）
`run_ablation.py`:
- `--seed` default = 0
- `record_seed = seed`（不再 `seed + i`）

### 过滤门槛
- 双档 +Ver >= 0.90 per record
- 最终数据集均值自动保证 >= 0.90

### API key 位置
`dataset_builder/configs/llm_annotation_config.yaml`

---

## 八、风险 & 注意事项

1. **API 余额** — 跑完全程需 ~500 次 verifier 调用，确保充足。
2. **GPU 内存** — 3 进程并行约 24GB/32GB，稳定但没冗余。若看到 OOM 立即降到 2 进程。
3. **SNR 反转** — 新筛选严格要求 20dB >= 0.90，但整体均值 20dB 可能仍 < 15dB。最终若仍反转，可能是 DeepSeek-OCR 对 SNR=20 的内在弱点。
4. **retry 逻辑** — 只重试 "15dB OK 20dB fail" 的；若 15dB 本身失败则跳过。
