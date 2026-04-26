"""
deepsc.py
---------
DeepSC baseline: Transformer-based Joint Source-Channel Coding for text.

References:
  [1] H. Xie, Z. Qin, G. Y. Li, B.-H. Juang, "Deep Learning Enabled
      Semantic Communication Systems," IEEE TSP, vol. 69, 2021.
  [2] X. Peng et al., "A Robust Semantic Text Communication System,"
      IEEE TWC, vol. 23, no. 9, 2024.

Pipeline:
  text -> word embedding -> Transformer encoder -> channel symbols
  -> AWGN channel (SNR) -> noisy symbols
  -> Transformer decoder -> reconstructed text
"""

import json
import math
import os
import re
import time
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT_DIR / "dataset_builder" / "data" / "splits"

# ---------------------------------------------------------------------------
# 词汇表
# ---------------------------------------------------------------------------

PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]


def tokenize(text: str) -> list[str]:
    """简单的词级分词：小写 + 按空格/标点拆分。"""
    text = text.lower().strip()
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+(?:\.[0-9]+)?|[^\s]", text)
    return tokens


class Vocabulary:
    """词级词汇表。"""

    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.word2idx: dict[str, int] = {}
        self.idx2word: dict[int, str] = {}
        self.size = 0

    def build(self, texts: list[str]):
        counter = Counter()
        for t in texts:
            counter.update(tokenize(t))
        # 特殊标记
        for tok in SPECIAL_TOKENS:
            self.word2idx[tok] = self.size
            self.idx2word[self.size] = tok
            self.size += 1
        # 按频率添加
        for word, freq in counter.most_common():
            if freq >= self.min_freq:
                self.word2idx[word] = self.size
                self.idx2word[self.size] = word
                self.size += 1
        log.info(f"词汇表大小: {self.size} (min_freq={self.min_freq})")

    def encode(self, text: str, max_len: int) -> list[int]:
        """文本 -> 索引序列 (含 SOS/EOS, 截断到 max_len)。"""
        tokens = tokenize(text)
        indices = [self.word2idx[SOS_TOKEN]]
        for tok in tokens[: max_len - 2]:
            indices.append(self.word2idx.get(tok, self.word2idx[UNK_TOKEN]))
        indices.append(self.word2idx[EOS_TOKEN])
        return indices

    def decode(self, indices: list[int]) -> str:
        """索引序列 -> 文本。"""
        words = []
        for idx in indices:
            w = self.idx2word.get(idx, UNK_TOKEN)
            if w == EOS_TOKEN:
                break
            if w in (PAD_TOKEN, SOS_TOKEN):
                continue
            words.append(w)
        return " ".join(words)

    def save(self, path: Path):
        data = {"min_freq": self.min_freq, "word2idx": self.word2idx}
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def load(self, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        self.min_freq = data["min_freq"]
        self.word2idx = data["word2idx"]
        self.idx2word = {int(v): k for k, v in self.word2idx.items()}
        self.size = len(self.word2idx)


# ---------------------------------------------------------------------------
# 数据集
# ---------------------------------------------------------------------------

class TextDataset(Dataset):
    """从 JSONL 文件加载文本记录。"""

    def __init__(self, jsonl_path: Path, vocab: Vocabulary, max_len: int = 256):
        self.records = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                self.records.append(rec)
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        text = self.records[idx]["text"]
        indices = self.vocab.encode(text, self.max_len)
        return torch.tensor(indices, dtype=torch.long), self.records[idx]["id"]


def collate_fn(batch):
    """将不等长序列填充到同一批次的最大长度。"""
    seqs, ids = zip(*batch)
    max_len = max(len(s) for s in seqs)
    padded = torch.zeros(len(seqs), max_len, dtype=torch.long)
    for i, s in enumerate(seqs):
        padded[i, : len(s)] = s
    return padded, list(ids)


# ---------------------------------------------------------------------------
# DeepSC 模型
# ---------------------------------------------------------------------------

class AWGNChannel(nn.Module):
    """AWGN 信道层：功率归一化 + 高斯噪声。"""

    def forward(self, x: torch.Tensor, snr_db: float) -> torch.Tensor:
        # 功率归一化
        power = torch.mean(x ** 2)
        x_norm = x / (torch.sqrt(power) + 1e-9)
        # SNR -> 噪声方差
        snr_linear = 10 ** (snr_db / 10)
        noise_std = 1.0 / math.sqrt(2 * snr_linear)
        noise = torch.randn_like(x_norm) * noise_std
        return x_norm + noise


class SemanticEncoder(nn.Module):
    """语义编码器：Embedding + Transformer Encoder + 信道映射。"""

    def __init__(self, vocab_size: int, d_model: int = 128, nhead: int = 8,
                 num_layers: int = 4, channel_dim: int = 16, max_len: int = 512):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoding = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.channel_proj = nn.Linear(d_model, channel_dim)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L) 词索引
        pad_mask: (B, L) True 表示填充位置
        返回: (B, L, channel_dim) 信道符号
        """
        emb = self.embedding(x) + self.pos_encoding[:, :x.size(1), :]
        out = self.transformer(emb, src_key_padding_mask=pad_mask)
        symbols = self.channel_proj(out)
        return symbols


class SemanticDecoder(nn.Module):
    """语义解码器：Transformer Decoder -> 词汇表概率。"""

    def __init__(self, vocab_size: int, d_model: int = 128, nhead: int = 8,
                 num_layers: int = 4, channel_dim: int = 16, max_len: int = 512):
        super().__init__()
        self.channel_proj = nn.Linear(channel_dim, d_model)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoding = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, channel_out: torch.Tensor, tgt: torch.Tensor,
                memory_pad_mask: torch.Tensor, tgt_pad_mask: torch.Tensor) -> torch.Tensor:
        """
        channel_out: (B, L_src, channel_dim) 信道输出
        tgt: (B, L_tgt) 目标词索引 (teacher forcing)
        返回: (B, L_tgt, vocab_size) logits
        """
        memory = self.channel_proj(channel_out)
        tgt_emb = self.embedding(tgt) + self.pos_encoding[:, :tgt.size(1), :]
        # 因果掩码
        tgt_len = tgt.size(1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(tgt_len).to(tgt.device)
        out = self.transformer(
            tgt_emb, memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=memory_pad_mask,
        )
        logits = self.fc_out(out)
        return logits


class DeepSCModel(nn.Module):
    """完整的 DeepSC 模型：编码器 + 信道 + 解码器。"""

    def __init__(self, vocab_size: int, d_model: int = 128, nhead: int = 8,
                 num_layers: int = 4, channel_dim: int = 16, max_len: int = 512):
        super().__init__()
        self.encoder = SemanticEncoder(vocab_size, d_model, nhead, num_layers, channel_dim, max_len)
        self.channel = AWGNChannel()
        self.decoder = SemanticDecoder(vocab_size, d_model, nhead, num_layers, channel_dim, max_len)
        self.vocab_size = vocab_size

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, snr_db: float) -> torch.Tensor:
        """
        src: (B, L) 源文本索引
        tgt: (B, L) 目标文本索引 (teacher forcing, 包含 SOS 前缀)
        返回: (B, L, vocab_size) logits
        """
        pad_idx = 0
        src_pad_mask = (src == pad_idx)
        tgt_pad_mask = (tgt == pad_idx)

        # 编码 → 信道 → 解码
        symbols = self.encoder(src, src_pad_mask)
        noisy_symbols = self.channel(symbols, snr_db)
        logits = self.decoder(noisy_symbols, tgt, src_pad_mask, tgt_pad_mask)
        return logits

    @torch.no_grad()
    def greedy_decode(self, src: torch.Tensor, snr_db: float, max_len: int,
                      sos_idx: int, eos_idx: int) -> list[list[int]]:
        """贪心解码：逐步生成目标序列。"""
        self.eval()
        pad_idx = 0
        src_pad_mask = (src == pad_idx)
        symbols = self.encoder(src, src_pad_mask)
        noisy_symbols = self.channel(symbols, snr_db)

        batch_size = src.size(0)
        device = src.device

        # 初始化 (B, 1) 为 SOS
        generated = torch.full((batch_size, 1), sos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            tgt_pad_mask = (generated == pad_idx)
            logits = self.decoder(noisy_symbols, generated, src_pad_mask, tgt_pad_mask)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # (B, 1)
            generated = torch.cat([generated, next_token], dim=1)
            finished |= (next_token.squeeze(-1) == eos_idx)
            if finished.all():
                break

        return [seq.tolist() for seq in generated]


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------

def train_deepsc(
    train_jsonl: Path,
    vocab: Vocabulary,
    save_dir: Path,
    max_len: int = 256,
    d_model: int = 128,
    channel_dim: int = 16,
    num_layers: int = 4,
    nhead: int = 8,
    epochs: int = 80,
    batch_size: int = 4,
    lr: float = 1e-3,
    train_snr_db: float = 10.0,
):
    """训练 DeepSC 模型。"""
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = TextDataset(train_jsonl, vocab, max_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    model = DeepSCModel(
        vocab_size=vocab.size, d_model=d_model, nhead=nhead,
        num_layers=num_layers, channel_dim=channel_dim, max_len=max_len,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    pad_idx = vocab.word2idx[PAD_TOKEN]

    log.info(f"开始训练 DeepSC: {epochs} epochs, SNR={train_snr_db}dB, device={device}")
    log.info(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0

        for batch_src, _ in loader:
            batch_src = batch_src.to(device)
            # Teacher forcing: 输入 = src[:-1], 目标 = src[1:]
            tgt_input = batch_src[:, :-1]
            tgt_target = batch_src[:, 1:]

            logits = model(batch_src, tgt_input, train_snr_db)
            loss = F.cross_entropy(
                logits.reshape(-1, vocab.size),
                tgt_target.reshape(-1),
                ignore_index=pad_idx,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)

        if epoch % 10 == 0 or epoch == 1:
            log.info(f"  Epoch {epoch:3d}/{epochs}: loss={avg_loss:.4f}, lr={scheduler.get_last_lr()[0]:.6f}")

    # 保存模型和词汇表
    ckpt_path = save_dir / "deepsc_model.pt"
    torch.save(model.state_dict(), ckpt_path)
    vocab.save(save_dir / "vocab.json")
    log.info(f"模型已保存到 {ckpt_path}")

    return model


# ---------------------------------------------------------------------------
# 评估
# ---------------------------------------------------------------------------

def evaluate_deepsc(
    model: DeepSCModel,
    vocab: Vocabulary,
    test_records: list[dict],
    snr_db: float,
    max_len: int = 256,
    device: torch.device = None,
) -> list[dict]:
    """在指定 SNR 下评估 DeepSC，返回结果列表。"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    sos_idx = vocab.word2idx[SOS_TOKEN]
    eos_idx = vocab.word2idx[EOS_TOKEN]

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
    for rec in test_records:
        t0 = time.time()
        original_text = rec["text"]
        src_indices = vocab.encode(original_text, max_len)
        src_tensor = torch.tensor([src_indices], dtype=torch.long, device=device)

        decoded_indices = model.greedy_decode(src_tensor, snr_db, max_len, sos_idx, eos_idx)
        decoded_text = vocab.decode(decoded_indices[0])

        latency = time.time() - t0

        # 压缩比 = 原始文本 token 数 / 信道符号数
        # DeepSC 的信道符号数 = 序列长度 × channel_dim
        n_text_tokens = len(tokenize(original_text))
        n_channel_symbols = len(src_indices)  # 编码序列长度
        compression_ratio = round(n_text_tokens / max(n_channel_symbols, 1), 2)

        score = rouge_l(original_text, decoded_text)
        results.append({
            "record_id": rec["id"],
            "method": "deepsc",
            "snr_db": snr_db,
            "original_text": original_text,
            "decoded_text": decoded_text,
            "rouge_l": score,
            "compression_ratio": compression_ratio,
            "latency_s": round(latency, 3),
        })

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


def build_vocab_from_splits(min_freq: int = 2) -> Vocabulary:
    """从所有 splits 构建词汇表。"""
    texts = []
    for p in sorted(SPLITS_DIR.glob("*.jsonl")):
        for rec in load_records(p):
            texts.append(rec["text"])
    vocab = Vocabulary(min_freq=min_freq)
    vocab.build(texts)
    return vocab


def run_deepsc_baseline(
    n_records: int = 10,
    snr_levels: list[float] = None,
    output_dir: Path = None,
    max_len: int = 256,
    epochs: int = 80,
    train_snr_db: float = 10.0,
) -> dict[float, list[dict]]:
    """完整运行 DeepSC baseline：构建词汇表 → 训练 → 评估。"""
    if snr_levels is None:
        snr_levels = [15.0, 20.0, 25.0]
    if output_dir is None:
        output_dir = ROOT_DIR / "output" / "baseline_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    save_dir = ROOT_DIR / "baseline" / "checkpoints"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 构建词汇表
    log.info("=" * 60)
    log.info("DeepSC Baseline: 开始")
    log.info("=" * 60)
    vocab = build_vocab_from_splits(min_freq=2)

    # 2. 训练（使用验证集）
    val_files = sorted(SPLITS_DIR.glob("*_val.jsonl"))
    # 合并所有验证集
    train_jsonl = save_dir / "train_combined.jsonl"
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(train_jsonl, "w", encoding="utf-8") as fout:
        for vf in val_files:
            for line in open(vf, "r", encoding="utf-8"):
                fout.write(line)

    model = train_deepsc(
        train_jsonl=train_jsonl,
        vocab=vocab,
        save_dir=save_dir,
        max_len=max_len,
        epochs=epochs,
        train_snr_db=train_snr_db,
    )

    # 3. 加载测试记录
    test_files = sorted(SPLITS_DIR.glob("*_test.jsonl"))
    test_records = []
    for tf in test_files:
        test_records.extend(load_records(tf))
    # 采样
    if n_records < len(test_records):
        import random
        random.seed(42)
        test_records = random.sample(test_records, n_records)
    log.info(f"测试记录数: {len(test_records)}")

    # 4. 在各 SNR 下评估
    all_results = {}
    for snr in snr_levels:
        log.info(f"\n评估 SNR={snr} dB ...")
        results = evaluate_deepsc(model, vocab, test_records, snr, max_len, device)
        all_results[snr] = results

        # 保存 JSONL
        out_path = output_dir / f"deepsc_snr_{int(snr)}dB.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        avg_rouge = np.mean([r["rouge_l"] for r in results])
        avg_cr = np.mean([r["compression_ratio"] for r in results])
        log.info(f"  SNR={snr}dB: 平均 ROUGE-L={avg_rouge:.4f}, 平均压缩比={avg_cr:.2f}x")

    log.info("DeepSC Baseline: 完成")
    return all_results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="DeepSC Baseline")
    parser.add_argument("--n-records", type=int, default=10)
    parser.add_argument("--snr-levels", type=float, nargs="+", default=[15, 20, 25])
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--train-snr", type=float, default=10.0)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    out = Path(args.output_dir) if args.output_dir else None
    run_deepsc_baseline(
        n_records=args.n_records,
        snr_levels=args.snr_levels,
        output_dir=out,
        max_len=args.max_len,
        epochs=args.epochs,
        train_snr_db=args.train_snr,
    )
