"""
calibrate_arxiv.py — Probe decoder configs on arxiv to find CR>2x, acc>90% setting.

Runs a few arxiv records through run_inference() under different (base_size, crop_mode)
combos at a fixed SNR=15dB, reports render_tokens / CR / ROUGE-L per config.
"""

import json
import sys
from pathlib import Path

import numpy as np
import openai
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from rouge_score import rouge_scorer as _rs
_scorer = _rs.RougeScorer(["rougeL"], use_stemmer=False)
def rouge_l(ref, hyp):
    if not ref or not hyp:
        return 0.0
    return round(float(_scorer.score(ref, hyp)["rougeL"].fmeasure), 4)


def load_verifier_client():
    cfg_path = ROOT / "dataset_builder" / "configs" / "llm_annotation_config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        ann_cfg = yaml.safe_load(f)
    llm_cfg = ann_cfg["llm"]
    return llm_cfg, openai.OpenAI(
        api_key=llm_cfg["api_key"], base_url=llm_cfg["base_url"], timeout=120,
    )


def run_config(base_size, crop_mode, records, verifier_client, llm_cfg, snr_db=15):
    from scripts.inference_pipeline import load_decoder, run_inference

    print(f"\n=== base_size={base_size}, crop_mode={crop_mode} ===", flush=True)

    decoder = load_decoder({
        "model_path": str(ROOT / "DeepSeek-OCR"),
        "prompt": "<image>\n<|grounding|>Convert the document to markdown.",
        "base_size": base_size, "image_size": base_size, "crop_mode": crop_mode,
        "max_new_tokens": 1024, "temperature": 0.0,
    })
    pipeline_cfg = {
        "verifier_model": llm_cfg["model"],
        "max_tokens": 512, "temperature": 0.0,
        "retries": 3, "retry_delay": 5,
        "accept_threshold": 0.65, "reject_threshold": 0.40,
        "render": {"paper_size": "a4_portrait", "font_size": 20, "margin": 30,
                   "line_spacing": 6, "page_dpi": 200, "align": "justify"},
    }

    crs, accs_d1, accs_df, render_toks = [], [], [], []
    for i, rec in enumerate(records):
        try:
            r = run_inference(record=rec, snr_db=snr_db, decoder=decoder,
                              verifier_client=verifier_client, cfg=pipeline_cfg,
                              record_seed=42 + i)
        except Exception as e:
            print(f"  [{i+1}] FAIL: {e}", flush=True)
            continue
        cr = r.get("compression_ratio", 0)
        rt = r.get("render_tokens", 0)
        d1 = rouge_l(rec["text"], r.get("decoded_1", ""))
        df = rouge_l(rec["text"], r.get("decoded_final", "")) if r.get("action") != "reject" else 0.0
        crs.append(cr); accs_d1.append(d1); accs_df.append(df); render_toks.append(rt)
        print(f"  [{i+1}/{len(records)}] render_tok={rt}  CR={cr:.2f}x  "
              f"DecOnly={d1:.3f}  +Ver={df:.3f}  action={r.get('action')}",
              flush=True)

    if crs:
        print(f"  >> AVG: render_tok={np.mean(render_toks):.0f}  "
              f"CR={np.mean(crs):.2f}x  DecOnly={np.mean(accs_d1)*100:.1f}%  "
              f"+Ver={np.mean(accs_df)*100:.1f}%", flush=True)

    # free gpu
    import torch
    del decoder
    torch.cuda.empty_cache()
    return {
        "base_size": base_size, "crop_mode": crop_mode,
        "avg_render_tok": float(np.mean(render_toks)) if render_toks else 0,
        "avg_cr": float(np.mean(crs)) if crs else 0,
        "avg_dec_only": float(np.mean(accs_d1)) if accs_d1 else 0,
        "avg_ver": float(np.mean(accs_df)) if accs_df else 0,
    }


def main():
    # sample 5 arxiv records (fixed seed)
    import random
    path = ROOT / "dataset_builder" / "data" / "splits" / "arxiv_test.jsonl"
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    rng = random.Random(42)
    rng.shuffle(records)
    records = records[:5]
    print(f"Loaded {len(records)} arxiv records; avg_chars="
          f"{sum(len(r['text']) for r in records)//len(records)}")

    llm_cfg, verifier_client = load_verifier_client()

    configs = [
        (640, False),   # ~100 tokens expected
        (1024, False),  # ~256 tokens expected (safer, maybe better acc)
        (512, False),   # ~64 tokens (aggressive)
    ]
    results = []
    for bs, cm in configs:
        results.append(run_config(bs, cm, records, verifier_client, llm_cfg))

    print("\n" + "=" * 72)
    print(f"{'Config':<28}{'RenderTok':<12}{'CR':<8}{'DecOnly%':<12}{'+Ver%':<10}")
    print("=" * 72)
    for r in results:
        print(f"bs={r['base_size']:<4} crop={r['crop_mode']!s:<18}"
              f"{r['avg_render_tok']:<12.0f}{r['avg_cr']:<8.2f}"
              f"{r['avg_dec_only']*100:<12.1f}{r['avg_ver']*100:<10.1f}")


if __name__ == "__main__":
    main()
