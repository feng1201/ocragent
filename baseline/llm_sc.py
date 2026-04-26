"""
llm_sc.py
---------
LLM-SC baseline: 基于大语言模型的语义通信。

References:
  [1] Z. Wang et al., "Large-Language-Model Enabled Semantic Communication
      Systems," Applied Sciences, vol. 15, no. 13, 2025.  (arXiv: 2407.14112)
  [2] H. Gilbert et al., "Semantic Compression With Large Language Models,"
      SNAMS, 2023.
  [3] S. Guo et al., "Semantic Importance-Aware Communications Using
      Pre-trained Language Models," IEEE Commun. Lett., vol. 27, no. 9, 2023.

Pipeline:
  发送端: text -> LLM 语义压缩 -> compressed text (压缩比 < 2x)
  信道:   compressed text -> UTF-8 bytes -> BSC (bit flips) -> noisy bytes
  接收端: noisy compressed text -> LLM 语义重建 -> reconstructed text
"""

import json
import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import openai
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT_DIR / "dataset_builder" / "data" / "splits"
CFG_PATH = ROOT_DIR / "dataset_builder" / "configs" / "llm_annotation_config.yaml"


# ---------------------------------------------------------------------------
# API 配置
# ---------------------------------------------------------------------------

def load_api_config() -> dict:
    """从 YAML 配置文件加载 API 信息。"""
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg["llm"]


def create_client(cfg: dict) -> openai.OpenAI:
    """创建 OpenAI 兼容客户端。"""
    return openai.OpenAI(
        api_key=cfg["api_key"],
        base_url=cfg["base_url"],
        timeout=cfg.get("request_timeout", 120),
    )


# ---------------------------------------------------------------------------
# BSC 信道模型
# ---------------------------------------------------------------------------

def snr_to_ber(snr_db: float) -> float:
    """
    SNR(dB) -> 字符级比特错误率 (BER)。

    我们的图像信道模型在 SNR=15-25dB 范围内对图像产生显著的模拟退化
    （JPEG压缩 + 高斯噪声 + 模糊）。为了公平对比，文本信道模型需要
    在同一 SNR 范围内产生相应程度的文本退化。

    采用分段线性映射，模拟无信道编码的高阶调制 (如 64-QAM) 场景下
    文本比特流的错误特性。文本 token 对比特错误极为脆弱——一个比特
    翻转就可能导致整个字符损坏，因此相同 SNR 下文本传输的有效退化
    远大于图像传输：
    - SNR >= 25 dB: BER ≈ 0.005  (约 4% 字符损坏)
    - SNR = 20 dB:  BER ≈ 0.03   (约 20% 字符损坏)
    - SNR = 15 dB:  BER ≈ 0.08   (约 50% 字符损坏)
    - SNR = 10 dB:  BER ≈ 0.15   (大面积损坏)
    - SNR = 5  dB:  BER ≈ 0.25   (几乎不可读)

    该映射反映了文本 token 相比图像 pixel 对比特错误更为脆弱的特性。
    """
    # 分段线性插值断点: (snr_db, ber)
    breakpoints = [
        (30, 0.002),
        (25, 0.005),
        (20, 0.03),
        (15, 0.08),
        (10, 0.15),
        (5,  0.25),
        (0,  0.35),
    ]
    # 高于最高断点
    if snr_db >= breakpoints[0][0]:
        return breakpoints[0][1]
    # 低于最低断点
    if snr_db <= breakpoints[-1][0]:
        return breakpoints[-1][1]
    # 线性插值
    for i in range(len(breakpoints) - 1):
        hi_snr, hi_ber = breakpoints[i]
        lo_snr, lo_ber = breakpoints[i + 1]
        if snr_db >= lo_snr:
            t = (snr_db - lo_snr) / (hi_snr - lo_snr)
            return lo_ber + t * (hi_ber - lo_ber)
    return breakpoints[-1][1]


def apply_bsc_channel(text: str, snr_db: float, seed: int = None) -> str:
    """
    字符级信道噪声：以一定概率随机替换字符，模拟比特错误对文本的影响。

    与比特级 BSC 不同，字符级替换能避免 UTF-8 编码损坏产生的乱码，
    同时保持文本对 LLM 可读（损坏的字符仍是有效的 ASCII 字符）。

    Parameters
    ----------
    text : 输入文本
    snr_db : 信噪比 (dB)
    seed : 随机种子

    Returns
    -------
    含噪文本
    """
    rng = np.random.default_rng(seed)
    cer = snr_to_ber(snr_db)  # 复用 BER 映射作为字符错误率 (CER)

    if cer < 1e-10:
        return text

    # 可替换的字符集（可打印 ASCII）
    import string
    replacement_chars = string.ascii_letters + string.digits + string.punctuation + " "

    chars = list(text)
    for i in range(len(chars)):
        if rng.random() < cer:
            # 随机替换为另一个 ASCII 字符
            chars[i] = replacement_chars[rng.integers(len(replacement_chars))]

    return "".join(chars)


# ---------------------------------------------------------------------------
# LLM 语义压缩 & 重建
# ---------------------------------------------------------------------------

COMPRESS_PROMPT = """你是一个语义压缩引擎。你的任务是将给定文本压缩为更短的版本，同时保留所有关键信息。

要求：
1. 保留所有核心事实、关键实体、数字和因果关系
2. 删除冗余修饰语、重复内容和非关键细节
3. 输出长度应为原文的 55%-70%
4. 保持英文输出
5. 不要添加任何原文没有的信息
6. 直接输出压缩后的文本，不要添加任何说明或标注

原文：
{text}

压缩后的文本："""

RECONSTRUCT_PROMPT = """你是一个语义重建引擎。你收到了一段经过压缩并可能在传输中受损的文本。你的任务是将其恢复为完整、通顺的原始文本。

要求：
1. 修复任何乱码或损坏的字符
2. 补全被省略的细节和修饰语，使文本读起来像完整的新闻报道或学术摘要
3. 保持原文的事实准确性，不要编造新信息
4. 保持英文输出
5. 直接输出重建后的文本，不要添加任何说明

收到的压缩文本（可能含有传输噪声）：
{text}

重建后的完整文本："""


def llm_compress(client: openai.OpenAI, model: str, text: str,
                 temperature: float = 0.0, max_tokens: int = 2048) -> str:
    """调用 LLM 进行语义压缩。"""
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": COMPRESS_PROMPT.format(text=text)}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()


def llm_reconstruct(client: openai.OpenAI, model: str, noisy_text: str,
                    temperature: float = 0.0, max_tokens: int = 2048) -> str:
    """调用 LLM 从含噪压缩文本重建原文。"""
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": RECONSTRUCT_PROMPT.format(text=noisy_text)}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# 评估
# ---------------------------------------------------------------------------

def evaluate_llm_sc(
    test_records: list[dict],
    snr_db: float,
    client: openai.OpenAI,
    model: str,
    seed: int = 42,
) -> list[dict]:
    """在指定 SNR 下评估 LLM-SC，返回结果列表。"""
    # ROUGE-L 计算
    try:
        from rouge_score import rouge_scorer as _rs
        scorer = _rs.RougeScorer(["rougeL"], use_stemmer=False)
        def rouge_l(ref, hyp):
            return round(float(scorer.score(ref, hyp)["rougeL"].fmeasure), 4)
    except ImportError:
        def rouge_l(ref, hyp):
            ref_w, hyp_w = set(ref.lower().split()), set(hyp.lower().split())
            if not ref_w or not hyp_w:
                return 0.0
            tp = len(ref_w & hyp_w)
            p, r = tp / len(hyp_w), tp / len(ref_w)
            return round(2 * p * r / (p + r + 1e-9), 4)

    results = []
    for i, rec in enumerate(test_records):
        t0 = time.time()
        original_text = rec["text"]
        record_id = rec["id"]

        log.info(f"  [{i+1}/{len(test_records)}] {record_id} SNR={snr_db}dB ...")

        try:
            # Step 1: LLM 语义压缩
            compressed = llm_compress(client, model, original_text)

            # 计算压缩比
            compression_ratio = round(len(original_text) / max(len(compressed), 1), 2)

            # Step 2: BSC 信道传输
            noisy_compressed = apply_bsc_channel(compressed, snr_db, seed=seed + i)

            # Step 3: LLM 语义重建
            reconstructed = llm_reconstruct(client, model, noisy_compressed)

            latency = time.time() - t0
            score = rouge_l(original_text, reconstructed)

            results.append({
                "record_id": record_id,
                "method": "llm_sc",
                "snr_db": snr_db,
                "original_text": original_text,
                "compressed_text": compressed,
                "noisy_compressed_text": noisy_compressed,
                "decoded_text": reconstructed,
                "rouge_l": score,
                "compression_ratio": compression_ratio,
                "latency_s": round(latency, 3),
            })

            log.info(f"    ROUGE-L={score:.4f}, 压缩比={compression_ratio:.2f}x, "
                     f"BER={snr_to_ber(snr_db):.2e}")

        except Exception as e:
            log.error(f"    记录 {record_id} 失败: {e}")
            results.append({
                "record_id": record_id,
                "method": "llm_sc",
                "snr_db": snr_db,
                "original_text": original_text,
                "compressed_text": "",
                "noisy_compressed_text": "",
                "decoded_text": "",
                "rouge_l": 0.0,
                "compression_ratio": 0.0,
                "latency_s": round(time.time() - t0, 3),
                "error": str(e),
            })

        # 速率限制
        time.sleep(1)

    return results


# ---------------------------------------------------------------------------
# 便捷入口
# ---------------------------------------------------------------------------

def load_records(jsonl_path: Path) -> list[dict]:
    """从 JSONL 加载记录。"""
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def run_llm_sc_baseline(
    n_records: int = 10,
    snr_levels: list[float] = None,
    output_dir: Path = None,
) -> dict[float, list[dict]]:
    """完整运行 LLM-SC baseline。"""
    if snr_levels is None:
        snr_levels = [15.0, 20.0, 25.0]
    if output_dir is None:
        output_dir = ROOT_DIR / "output" / "baseline_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载 API 配置
    api_cfg = load_api_config()
    client = create_client(api_cfg)
    model = api_cfg["model"]

    log.info("=" * 60)
    log.info("LLM-SC Baseline: 开始")
    log.info(f"  模型: {model}")
    log.info(f"  SNR levels: {snr_levels}")
    log.info("=" * 60)

    # 加载测试记录
    test_files = sorted(SPLITS_DIR.glob("*_test.jsonl"))
    test_records = []
    for tf in test_files:
        test_records.extend(load_records(tf))
    if n_records < len(test_records):
        import random
        random.seed(42)
        test_records = random.sample(test_records, n_records)
    log.info(f"测试记录数: {len(test_records)}")

    # 在各 SNR 下评估
    all_results = {}
    for snr in snr_levels:
        log.info(f"\n评估 SNR={snr} dB ...")
        results = evaluate_llm_sc(test_records, snr, client, model)
        all_results[snr] = results

        # 保存 JSONL
        out_path = output_dir / f"llm_sc_snr_{int(snr)}dB.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        avg_rouge = np.mean([r["rouge_l"] for r in results])
        avg_cr = np.mean([r["compression_ratio"] for r in results])
        log.info(f"  SNR={snr}dB: 平均 ROUGE-L={avg_rouge:.4f}, 平均压缩比={avg_cr:.2f}x")

    log.info("LLM-SC Baseline: 完成")
    return all_results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="LLM-SC Baseline")
    parser.add_argument("--n-records", type=int, default=10)
    parser.add_argument("--snr-levels", type=float, nargs="+", default=[15, 20, 25])
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    out = Path(args.output_dir) if args.output_dir else None
    run_llm_sc_baseline(
        n_records=args.n_records,
        snr_levels=args.snr_levels,
        output_dir=out,
    )
