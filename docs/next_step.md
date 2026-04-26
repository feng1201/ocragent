# Task: Baseline Implementation and Comparative Evaluation

## Context

The current system implements:
- **Proposed method**: Image-based tokenization with dual-agent (DeepSeek-OCR Decoder + GLM-4.7 Verifier) closed-loop pipeline
- **Key results**: 2.11x+ compression ratio, 95-97% decoding accuracy (ROUGE-L), verifier filters 10-20% garbage at low SNR
- **Operating range**: SNR >= 12 dB with font_size=20, max_num=4

To validate the proposed method's advantages, we need 3-5 baseline methods for comparison under the same channel conditions and dataset.

---

## Goal 1: Implement Baseline Methods

All baseline code should be placed in `/root/OCR/baseline/`. Each baseline should:
1. Accept the same input text records from `dataset_builder/data/splits/`
2. Use the same channel model (`scripts/channel_model.py`) for fair comparison
3. Output decoded text for ROUGE-L computation
4. Report compression ratio (encoding tokens or bits / original text tokens)

### Baseline 1: DeepSC (必选, 经典 baseline)

**Paper:** Xie et al., "Deep Learning Enabled Semantic Communication Systems," IEEE TSP, 2021.

**Method:**
- End-to-end Transformer-based semantic encoder + decoder
- Directly encodes text into channel symbols, no image intermediary
- Joint source-channel coding (JSCC) paradigm

**Implementation approach:**
- Use the open-source DeepSC implementation (GitHub: `13274086/DeepSC`)
- Or re-implement simplified version: Transformer encoder → channel → Transformer decoder
- Pre-trained on English text corpus
- Evaluate BLEU/ROUGE on same test records under same SNR levels

**Comparison purpose:** Classic DL-based semantic communication — our method should show advantage in robustness and compression for long texts.

### Baseline 2: JPEG + LDPC Channel Coding (必选, 传统方法)

**Reference:** Standard engineering approach (no single paper; cite Shannon separation theorem)

**Method:**
- Text → render to image (same as our pipeline)
- Image → JPEG compression (variable quality)
- JPEG bitstream → LDPC channel coding → noisy channel → LDPC decoding → JPEG decoding
- Decoded image → Tesseract OCR → reconstructed text

**Implementation approach:**
- Reuse `text_to_image.py` for rendering
- JPEG compression at fixed quality levels (matching our channel model's JPEG quality per SNR)
- Simulate LDPC with standard BER curves (or use `pyldpc` library)
- Tesseract OCR for text extraction from decoded image
- Compute ROUGE-L against original text

**Comparison purpose:** Traditional separation-based approach — our method should outperform because JSCC avoids cliff effect.

### Baseline 3: Direct Text Tokenization + Channel Coding

**Reference:** Classic source-channel separation approach

**Method:**
- Text → UTF-8 bytes → Huffman/arithmetic coding → LDPC channel coding → noisy channel → decoding
- No image intermediary, no semantic understanding
- Bit errors cause character corruption

**Implementation approach:**
- Encode text as bytes
- Apply bit-level channel noise (BSC with crossover probability derived from SNR)
- Decode bytes back to text (with possible garbled characters)
- Compute ROUGE-L

**Comparison purpose:** Shows why semantic-level encoding (ours) is better than bit-level encoding under noise.

### Baseline 4: LLM-based Semantic Communication (推荐)

**Papers:**
- Jiang et al., "Large Language Model for Semantic Communication," arXiv, 2024
- Seo et al., "Semantic Communication with Large Language Models," IEEE WCL, 2024

**Method:**
- Text → LLM semantic compression (extract key information / summary)
- Compressed representation → channel → receive
- LLM reconstruction from compressed representation

**Implementation approach:**
- Use GLM-4.7 (same API) to compress text into semantic summary
- Transmit compressed text through simulated channel (character-level noise)
- Use GLM-4.7 to reconstruct full text from noisy compressed version
- Compute ROUGE-L and compression ratio

**Comparison purpose:** Shows that our image-based tokenization is more robust than text-based LLM compression under channel noise (image tokens are more noise-resilient than text tokens).

### Baseline 5: Decoder-Only (消融 baseline, 已有数据)

**Method:**
- Same pipeline as proposed method, but skip Verifier Agent entirely
- Always accept decoder's first output (decoded_1)
- No quality gating, no recovery

**Implementation:** Already implemented — use `decoded_1` column from existing results.

**Comparison purpose:** Ablation study showing Verifier Agent's value in reliability.

---

## Goal 2: Unified Evaluation Framework

Create a unified evaluation script that runs all methods on the same records:

```bash
python baseline/run_all_baselines.py \
  --n-records 10 \
  --snr-levels 15 20 25 \
  --output-dir output/baseline_results/
```

### Metrics to report for all methods:

| Metric | Description |
|--------|-------------|
| Compression Ratio | encoding_tokens / original_text_tokens |
| ROUGE-L (F1) | Decoding accuracy (解码正确率) |
| BLEU-4 | N-gram precision (optional) |
| Acceptance Rate | % of outputs above quality threshold (only for methods with verifier) |
| Latency | End-to-end time per record |

### Output format:

Each baseline produces a JSONL file with:
```json
{
  "record_id": "dm-000111",
  "method": "deepsc",
  "snr_db": 15,
  "original_text": "...",
  "decoded_text": "...",
  "rouge_l": 0.85,
  "compression_ratio": 3.2,
  "latency_s": 1.5
}
```

---

## Goal 3: Comparison Table for Paper

Generate a LaTeX-ready comparison table:

| Method | Compression | SNR=15 | SNR=20 | SNR=25 |
|--------|-------------|--------|--------|--------|
| Text + LDPC | 1.0x | ? | ? | ? |
| JPEG + LDPC + OCR | ~1.5x | ? | ? | ? |
| DeepSC | ~3x | ? | ? | ? |
| LLM-SC | ~5x | ? | ? | ? |
| Ours (Decoder only) | 2.1x | 85.8% | ? | ? |
| **Ours (Decoder+Verifier)** | **2.1x** | **95.1%*** | ? | ? |

*Accepted records only; garbage filtered.

---

## Priority and Timeline

1. **P0 (immediate):** Baseline 5 (Decoder-Only ablation) — already done, just format results
2. **P1 (next):** Baseline 2 (JPEG+LDPC+OCR) — straightforward, uses existing tools
3. **P1 (next):** Baseline 3 (Direct text encoding) — simple to implement
4. **P2 (after):** Baseline 1 (DeepSC) — needs model download/training, most complex
5. **P2 (after):** Baseline 4 (LLM-SC) — uses same API, moderate complexity
