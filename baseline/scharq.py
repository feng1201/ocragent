"""
scharq.py
---------
SCHARQ baseline: Deep Source-Channel Coding with Semantic HARQ for text.

References:
  [1] P. Jiang, C.-K. Wen, S. Jin, G. Y. Li, "Deep Source-Channel Coding
      for Sentence Semantic Transmission with HARQ,"
      IEEE Transactions on Communications, vol. 70, no. 8, pp. 5225-5240,
      Aug. 2022.  DOI: 10.1109/TCOMM.2022.3180997  (arXiv: 2106.03009)

Pipeline:
  Transmitter:
    text -> sentence splitting -> per-sentence semantic encoder
    -> channel symbols (fixed codeword length per sentence)
  Channel:
    AWGN with SNR-dependent noise
  Receiver:
    noisy symbols -> semantic decoder -> reconstructed sentence
    -> Sim32 similarity detector checks semantic fidelity
    -> if below threshold, request HARQ retransmission (up to max rounds)
    -> combine multi-round received symbols for improved decoding

Key idea:
  - End-to-end JSCC architecture (like DeepSC) but adds HARQ protocol
  - Sim32 network replaces CRC for semantic-level error detection
  - Retransmission of noisy sentences improves reliability
  - RS channel coding can be combined (SC-RS-HARQ variant)

Limitation for long texts:
  - Fixed codeword length per sentence causes information loss on long sentences
  - Sentence-level processing loses cross-sentence coherence
  - HARQ retransmission adds latency and does not help with inherent
    compression loss from the semantic encoder
  - Trained on short sentences (European Parliament), degrades on long-form text
"""

import json
import logging
import math
import os
import re
import time
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT_DIR / "dataset_builder" / "data" / "splits"


# ---------------------------------------------------------------------------
# Simple sentence-level vocabulary (shared with DeepSC-style encoding)
# ---------------------------------------------------------------------------

PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]


def tokenize(text: str) -> list[str]:
    text = text.lower().strip()
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+(?:\.[0-9]+)?|[^\s]", text)


class Vocabulary:
    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.word2idx: dict[str, int] = {}
        self.idx2word: dict[int, str] = {}
        self.size = 0

    def build(self, texts: list[str]):
        from collections import Counter
        counter = Counter()
        for t in texts:
            counter.update(tokenize(t))
        for tok in SPECIAL_TOKENS:
            self.word2idx[tok] = self.size
            self.idx2word[self.size] = tok
            self.size += 1
        for word, freq in counter.most_common():
            if freq >= self.min_freq:
                self.word2idx[word] = self.size
                self.idx2word[self.size] = word
                self.size += 1
        log.info(f"Vocabulary size: {self.size} (min_freq={self.min_freq})")

    def encode(self, text: str, max_len: int) -> list[int]:
        tokens = tokenize(text)
        indices = [self.word2idx[SOS_TOKEN]]
        for tok in tokens[:max_len - 2]:
            indices.append(self.word2idx.get(tok, self.word2idx[UNK_TOKEN]))
        indices.append(self.word2idx[EOS_TOKEN])
        return indices

    def decode(self, indices: list[int]) -> str:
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
# Sentence splitter
# ---------------------------------------------------------------------------

def split_sentences(text: str) -> list[str]:
    """Split text into sentences for per-sentence processing."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 3]


# ---------------------------------------------------------------------------
# SCHARQ model (simplified Transformer-based JSCC + HARQ)
# ---------------------------------------------------------------------------

if HAS_TORCH:
    class AWGNChannel(nn.Module):
        def forward(self, x: torch.Tensor, snr_db: float) -> torch.Tensor:
            power = torch.mean(x ** 2)
            x_norm = x / (torch.sqrt(power) + 1e-9)
            snr_linear = 10 ** (snr_db / 10)
            noise_std = 1.0 / math.sqrt(2 * snr_linear)
            noise = torch.randn_like(x_norm) * noise_std
            return x_norm + noise

    class SentenceEncoder(nn.Module):
        """Per-sentence semantic encoder: Embedding + small Transformer -> fixed-length codeword."""
        def __init__(self, vocab_size, d_model=64, nhead=4, num_layers=2,
                     codeword_dim=32, max_len=64):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
            self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
                dropout=0.1, batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            # Pool to fixed-length codeword
            self.pool_proj = nn.Linear(d_model, codeword_dim)

        def forward(self, x, pad_mask):
            emb = self.embedding(x) + self.pos[:, :x.size(1), :]
            out = self.transformer(emb, src_key_padding_mask=pad_mask)
            # Mean pool non-padded positions
            mask_expanded = (~pad_mask).unsqueeze(-1).float()
            pooled = (out * mask_expanded).sum(dim=1) / (mask_expanded.sum(dim=1) + 1e-9)
            codeword = self.pool_proj(pooled)
            return codeword

    class SentenceDecoder(nn.Module):
        """Decode fixed-length codeword back to sentence token sequence."""
        def __init__(self, vocab_size, d_model=64, nhead=4, num_layers=2,
                     codeword_dim=32, max_len=64):
            super().__init__()
            self.codeword_proj = nn.Linear(codeword_dim, d_model)
            self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
            self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
                dropout=0.1, batch_first=True
            )
            self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
            self.fc_out = nn.Linear(d_model, vocab_size)

        def forward(self, codeword, tgt, tgt_pad_mask):
            memory = self.codeword_proj(codeword).unsqueeze(1)  # (B, 1, d_model)
            tgt_emb = self.embedding(tgt) + self.pos[:, :tgt.size(1), :]
            tgt_len = tgt.size(1)
            causal = nn.Transformer.generate_square_subsequent_mask(tgt_len).to(tgt.device)
            out = self.transformer(tgt_emb, memory, tgt_mask=causal,
                                   tgt_key_padding_mask=tgt_pad_mask)
            return self.fc_out(out)

    class Sim32(nn.Module):
        """
        Similarity detection network (Sim32): estimates semantic similarity
        between original and decoded sentence codewords.
        Replaces CRC for semantic-level error detection in HARQ.
        """
        def __init__(self, codeword_dim=32):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(codeword_dim * 2, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Sigmoid(),
            )

        def forward(self, codeword_orig, codeword_decoded):
            combined = torch.cat([codeword_orig, codeword_decoded], dim=-1)
            return self.net(combined).squeeze(-1)

    class SCHARQModel(nn.Module):
        """Full SCHARQ model: sentence encoder + channel + decoder + Sim32."""
        def __init__(self, vocab_size, d_model=64, nhead=4, num_layers=2,
                     codeword_dim=32, max_len=64):
            super().__init__()
            self.encoder = SentenceEncoder(vocab_size, d_model, nhead,
                                           num_layers, codeword_dim, max_len)
            self.channel = AWGNChannel()
            self.decoder = SentenceDecoder(vocab_size, d_model, nhead,
                                           num_layers, codeword_dim, max_len)
            self.sim32 = Sim32(codeword_dim)
            self.vocab_size = vocab_size

        def forward(self, src, tgt, snr_db):
            pad_mask_src = (src == 0)
            pad_mask_tgt = (tgt == 0)
            codeword = self.encoder(src, pad_mask_src)
            noisy_cw = self.channel(codeword, snr_db)
            logits = self.decoder(noisy_cw, tgt, pad_mask_tgt)
            return logits, codeword, noisy_cw

        @torch.no_grad()
        def harq_decode(self, src, snr_db, max_len, sos_idx, eos_idx,
                        max_rounds=3, sim_threshold=0.7):
            """
            HARQ-style decoding: transmit, check similarity, retransmit if needed.
            Combines codewords from multiple rounds.
            """
            self.eval()
            device = src.device
            pad_mask = (src == 0)
            codeword_orig = self.encoder(src, pad_mask)

            combined_cw = None
            best_decoded = None
            best_sim = 0.0

            for round_idx in range(max_rounds):
                noisy_cw = self.channel(codeword_orig, snr_db)

                if combined_cw is None:
                    combined_cw = noisy_cw
                else:
                    # Chase combining: average received codewords
                    combined_cw = (combined_cw * round_idx + noisy_cw) / (round_idx + 1)

                # Greedy decode from combined codeword
                generated = torch.full((1, 1), sos_idx, dtype=torch.long, device=device)
                for _ in range(max_len - 1):
                    tgt_pad = (generated == 0)
                    logits = self.decoder(combined_cw, generated, tgt_pad)
                    next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    generated = torch.cat([generated, next_tok], dim=1)
                    if next_tok.item() == eos_idx:
                        break

                # Re-encode decoded output to get decoded codeword
                decoded_pad = (generated == 0)
                decoded_cw = self.encoder(generated, decoded_pad)

                # Sim32 check
                sim = self.sim32(codeword_orig, decoded_cw).item()

                if sim > best_sim:
                    best_sim = sim
                    best_decoded = generated

                if sim >= sim_threshold:
                    break  # Semantic fidelity acceptable

            return best_decoded[0].tolist(), round_idx + 1, best_sim


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_scharq(
    train_texts: list[str],
    vocab: Vocabulary,
    save_dir: Path,
    sent_max_len: int = 64,
    d_model: int = 64,
    codeword_dim: int = 32,
    num_layers: int = 2,
    nhead: int = 4,
    epochs: int = 60,
    batch_size: int = 8,
    lr: float = 1e-3,
    train_snr_db: float = 10.0,
):
    """Train SCHARQ model on sentence-level data."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for SCHARQ training")

    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Collect all sentences
    all_sentences = []
    for text in train_texts:
        all_sentences.extend(split_sentences(text))
    log.info(f"Training sentences: {len(all_sentences)}")

    # Encode sentences
    encoded = []
    for sent in all_sentences:
        indices = vocab.encode(sent, sent_max_len)
        encoded.append(torch.tensor(indices, dtype=torch.long))

    model = SCHARQModel(
        vocab_size=vocab.size, d_model=d_model, nhead=nhead,
        num_layers=num_layers, codeword_dim=codeword_dim, max_len=sent_max_len,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    pad_idx = vocab.word2idx[PAD_TOKEN]

    log.info(f"Training SCHARQ: {epochs} epochs, SNR={train_snr_db}dB, device={device}")
    log.info(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0

        # Shuffle and batch
        np.random.shuffle(encoded)
        for batch_start in range(0, len(encoded), batch_size):
            batch_seqs = encoded[batch_start:batch_start + batch_size]
            if len(batch_seqs) < 2:
                continue

            max_len_batch = max(len(s) for s in batch_seqs)
            padded = torch.zeros(len(batch_seqs), max_len_batch, dtype=torch.long)
            for i, s in enumerate(batch_seqs):
                padded[i, :len(s)] = s
            padded = padded.to(device)

            tgt_input = padded[:, :-1]
            tgt_target = padded[:, 1:]

            logits, cw_orig, cw_noisy = model(padded, tgt_input, train_snr_db)

            # Reconstruction loss
            recon_loss = F.cross_entropy(
                logits.reshape(-1, vocab.size),
                tgt_target.reshape(-1),
                ignore_index=pad_idx,
            )

            # Sim32 loss: train to predict high similarity for same sentence
            sim_pred = model.sim32(cw_orig.detach(), cw_noisy.detach())
            sim_target = torch.ones(sim_pred.shape[0], device=device) * 0.8
            sim_loss = F.mse_loss(sim_pred, sim_target)

            loss = recon_loss + 0.1 * sim_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)
        if epoch % 10 == 0 or epoch == 1:
            log.info(f"  Epoch {epoch:3d}/{epochs}: loss={avg_loss:.4f}")

    ckpt_path = save_dir / "scharq_model.pt"
    torch.save(model.state_dict(), ckpt_path)
    vocab.save(save_dir / "scharq_vocab.json")
    log.info(f"Model saved to {ckpt_path}")

    return model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_scharq(
    model,
    vocab: Vocabulary,
    test_records: list[dict],
    snr_db: float,
    sent_max_len: int = 64,
    max_harq_rounds: int = 3,
    sim_threshold: float = 0.7,
    device=None,
) -> list[dict]:
    """Evaluate SCHARQ on test records."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    sos_idx = vocab.word2idx[SOS_TOKEN]
    eos_idx = vocab.word2idx[EOS_TOKEN]

    # ROUGE-L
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

        # Process sentence by sentence (key SCHARQ design)
        sentences = split_sentences(original_text)
        decoded_sentences = []
        total_rounds = 0
        total_codeword_symbols = 0

        for sent in sentences:
            indices = vocab.encode(sent, sent_max_len)
            src = torch.tensor([indices], dtype=torch.long, device=device)
            total_codeword_symbols += len(indices)

            decoded_indices, rounds, sim = model.harq_decode(
                src, snr_db, sent_max_len, sos_idx, eos_idx,
                max_rounds=max_harq_rounds, sim_threshold=sim_threshold,
            )
            decoded_sent = vocab.decode(decoded_indices)
            decoded_sentences.append(decoded_sent)
            total_rounds += rounds

        decoded_text = " ".join(decoded_sentences)
        latency = time.time() - t0

        # Compression ratio
        n_text_tokens = len(tokenize(original_text))
        compression_ratio = round(n_text_tokens / max(total_codeword_symbols, 1), 2)

        score = rouge_l(original_text, decoded_text)
        avg_rounds = total_rounds / max(len(sentences), 1)

        results.append({
            "record_id": record_id,
            "method": "scharq",
            "snr_db": snr_db,
            "original_text": original_text,
            "decoded_text": decoded_text,
            "rouge_l": score,
            "compression_ratio": compression_ratio,
            "avg_harq_rounds": round(avg_rounds, 2),
            "n_sentences": len(sentences),
            "latency_s": round(latency, 3),
        })

        log.info(f"    ROUGE-L={score:.4f}, CR={compression_ratio:.2f}x, "
                 f"avg_rounds={avg_rounds:.1f}")

    return results


# ---------------------------------------------------------------------------
# Full baseline run
# ---------------------------------------------------------------------------

def load_records(jsonl_path: Path) -> list[dict]:
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def build_vocab_from_splits(min_freq: int = 2) -> Vocabulary:
    texts = []
    for p in sorted(SPLITS_DIR.glob("*.jsonl")):
        for rec in load_records(p):
            texts.append(rec["text"])
    vocab = Vocabulary(min_freq=min_freq)
    vocab.build(texts)
    return vocab


def run_scharq_baseline(
    n_records: int = 10,
    snr_levels: list[float] = None,
    output_dir: Path = None,
    sent_max_len: int = 64,
    epochs: int = 60,
    train_snr_db: float = 10.0,
    max_harq_rounds: int = 3,
) -> dict[float, list[dict]]:
    """Full SCHARQ baseline: build vocab -> train -> evaluate."""
    if snr_levels is None:
        snr_levels = [15.0, 20.0, 25.0]
    if output_dir is None:
        output_dir = ROOT_DIR / "output" / "baseline_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    save_dir = ROOT_DIR / "baseline" / "checkpoints"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log.info("=" * 60)
    log.info("SCHARQ Baseline: start")
    log.info("=" * 60)

    # 1. Build vocabulary
    vocab = build_vocab_from_splits(min_freq=2)

    # 2. Collect training texts
    val_files = sorted(SPLITS_DIR.glob("*_val.jsonl"))
    train_texts = []
    for vf in val_files:
        for rec in load_records(vf):
            train_texts.append(rec["text"])
    log.info(f"Training texts: {len(train_texts)}")

    # 3. Train
    model = train_scharq(
        train_texts=train_texts,
        vocab=vocab,
        save_dir=save_dir,
        sent_max_len=sent_max_len,
        epochs=epochs,
        train_snr_db=train_snr_db,
    )

    # 4. Load test records
    test_files = sorted(SPLITS_DIR.glob("*_test.jsonl"))
    test_records = []
    for tf in test_files:
        test_records.extend(load_records(tf))
    if n_records < len(test_records):
        import random
        random.seed(42)
        test_records = random.sample(test_records, n_records)
    log.info(f"Test records: {len(test_records)}")

    # 5. Evaluate at each SNR
    all_results = {}
    for snr in snr_levels:
        log.info(f"\nEvaluating SNR={snr} dB ...")
        results = evaluate_scharq(
            model, vocab, test_records, snr,
            sent_max_len=sent_max_len,
            max_harq_rounds=max_harq_rounds,
            device=device,
        )
        all_results[snr] = results

        out_path = output_dir / f"scharq_snr_{int(snr)}dB.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        avg_rouge = np.mean([r["rouge_l"] for r in results])
        avg_cr = np.mean([r["compression_ratio"] for r in results])
        avg_rounds = np.mean([r["avg_harq_rounds"] for r in results])
        log.info(f"  SNR={snr}dB: avg ROUGE-L={avg_rouge:.4f}, "
                 f"avg CR={avg_cr:.2f}x, avg rounds={avg_rounds:.1f}")

    log.info("SCHARQ Baseline: done")
    return all_results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="SCHARQ Baseline")
    parser.add_argument("--n-records", type=int, default=10)
    parser.add_argument("--snr-levels", type=float, nargs="+", default=[15, 20, 25])
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--sent-max-len", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--train-snr", type=float, default=10.0)
    parser.add_argument("--max-harq-rounds", type=int, default=3)
    args = parser.parse_args()

    out = Path(args.output_dir) if args.output_dir else None
    run_scharq_baseline(
        n_records=args.n_records,
        snr_levels=args.snr_levels,
        output_dir=out,
        sent_max_len=args.sent_max_len,
        epochs=args.epochs,
        train_snr_db=args.train_snr,
        max_harq_rounds=args.max_harq_rounds,
    )
