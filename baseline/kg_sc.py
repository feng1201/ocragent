"""
kg_sc.py
--------
KG-SC baseline: Knowledge-Graph-driven Cognitive Semantic Communication.

References:
  [1] F. Zhou, Y. Li, M. Xu, L. Yuan, Q. Wu, R. Q. Hu, N. Al-Dhahir,
      "Cognitive Semantic Communication Systems Driven by Knowledge Graph:
      Principle, Implementation, and Performance Evaluation,"
      IEEE Transactions on Communications, vol. 72, no. 1, pp. 193-208,
      Jan. 2024.  DOI: 10.1109/TCOMM.2023.3318605  (arXiv: 2303.08546)
  [2] F. Zhou, Y. Li, X. Zhang, Q. Wu, X. Lei, R. Q. Hu,
      "Cognitive Semantic Communication Systems Driven by Knowledge Graph,"
      IEEE ICC, 2022.

Pipeline (simplified reproduction):
  Transmitter:
    text -> sentence splitting -> NER + relation extraction (triples)
    -> knowledge graph encoding -> compact triple-based symbols
  Channel:
    triple symbols -> AWGN channel (SNR-dependent noise on embeddings)
  Receiver:
    noisy triple symbols -> KG-based semantic alignment & correction
    -> text reconstruction from triples

Key idea:
  - Use (subject, predicate, object) triples as semantic symbols
  - Knowledge graph provides inference rules for error correction
  - Semantic alignment matches received triples to known KG patterns

Limitation for long texts:
  - Triple extraction loses narrative structure and contextual nuance
  - Reconstruction from triples produces structurally correct but
    semantically impoverished text (facts without prose quality)
  - KG coverage gaps cause information loss for domain-specific content
"""

import json
import logging
import math
import os
import re
import time
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT_DIR / "dataset_builder" / "data" / "splits"

# ---------------------------------------------------------------------------
# Simple NLP utilities for triple extraction (lightweight, no external deps)
# ---------------------------------------------------------------------------

# Common relation patterns for news/academic text
RELATION_PATTERNS = [
    (r"(\b[A-Z][a-z]+ [A-Z][a-z]+\b)\s+(?:said|told|announced|reported)\s+(?:that\s+)?(.*?)(?:\.|$)", "STATED"),
    (r"(\b[A-Z][a-z]+ [A-Z][a-z]+\b)\s+(?:is|was|are|were)\s+(?:a |an |the )?(.*?)(?:\.|,|$)", "IS_A"),
    (r"(\b[A-Z][a-z]+ [A-Z][a-z]+\b)\s+(?:visited|went to|traveled to)\s+(.*?)(?:\.|,|$)", "LOCATED_AT"),
    (r"(\b[A-Z][a-z]+ [A-Z][a-z]+\b)\s+(?:works for|joined|left)\s+(.*?)(?:\.|,|$)", "AFFILIATED_WITH"),
]

# Simple sentence splitter
def split_sentences(text: str) -> list[str]:
    """Split text into sentences."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 5]


def extract_entities(text: str) -> list[str]:
    """Simple named entity extraction using capitalization heuristics."""
    # Match capitalized phrases (2+ words) as potential entities
    entities = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', text)
    # Also match single capitalized words that aren't sentence starters
    words = text.split()
    for i, w in enumerate(words):
        if i > 0 and w[0].isupper() and w.isalpha() and len(w) > 2:
            if w not in ('The', 'This', 'That', 'These', 'Those', 'When',
                         'Where', 'Which', 'What', 'How', 'And', 'But', 'For'):
                entities.append(w)
    return list(set(entities))


def extract_triples(sentence: str) -> list[tuple[str, str, str]]:
    """
    Extract (subject, relation, object) triples from a sentence.
    Uses pattern matching and simple dependency heuristics.
    """
    triples = []

    # Try relation patterns
    for pattern, rel_type in RELATION_PATTERNS:
        matches = re.findall(pattern, sentence)
        for match in matches:
            if len(match) >= 2:
                subj = match[0].strip()[:50]
                obj = match[1].strip()[:50]
                if subj and obj:
                    triples.append((subj, rel_type, obj))

    # Fallback: extract entity pairs with generic "RELATED_TO" relation
    if not triples:
        entities = extract_entities(sentence)
        if len(entities) >= 2:
            triples.append((entities[0], "RELATED_TO", entities[1]))
        elif len(entities) == 1:
            # Use first noun phrase as object
            words = sentence.split()
            obj_candidate = " ".join(words[:min(5, len(words))])
            triples.append((entities[0], "CONTEXT", obj_candidate))

    # Ultimate fallback: compress sentence into a single "content" triple
    if not triples:
        words = sentence.split()
        mid = len(words) // 2
        subj = " ".join(words[:min(mid, 5)])
        obj = " ".join(words[mid:min(mid + 5, len(words))])
        triples.append((subj, "CONTAINS", obj))

    return triples


# ---------------------------------------------------------------------------
# Knowledge Graph (in-memory)
# ---------------------------------------------------------------------------

class SimpleKnowledgeGraph:
    """In-memory knowledge graph for semantic alignment and correction."""

    def __init__(self):
        self.triples: list[tuple[str, str, str]] = []
        self.entity_index: dict[str, set[int]] = {}  # entity -> triple indices
        self.relation_index: dict[str, set[int]] = {}

    def add_triple(self, subj: str, rel: str, obj: str):
        idx = len(self.triples)
        self.triples.append((subj, rel, obj))
        for entity in (subj, obj):
            key = entity.lower()
            if key not in self.entity_index:
                self.entity_index[key] = set()
            self.entity_index[key].add(idx)
        if rel not in self.relation_index:
            self.relation_index[rel] = set()
        self.relation_index[rel].add(idx)

    def find_similar(self, subj: str, rel: str, obj: str, threshold: float = 0.3) -> list[tuple[str, str, str]]:
        """Find triples similar to the query (for error correction)."""
        candidates = set()
        for entity in (subj, obj):
            key = entity.lower()
            # Exact match
            if key in self.entity_index:
                candidates.update(self.entity_index[key])
            # Partial match
            for known_key, indices in self.entity_index.items():
                if _string_similarity(key, known_key) > threshold:
                    candidates.update(indices)

        if not candidates:
            return []

        # Rank by similarity
        results = []
        for idx in candidates:
            t = self.triples[idx]
            sim = (_string_similarity(subj.lower(), t[0].lower()) +
                   _string_similarity(obj.lower(), t[2].lower()) +
                   (1.0 if rel == t[1] else 0.3)) / 3
            results.append((sim, t))

        results.sort(key=lambda x: -x[0])
        return [t for _, t in results[:3]]

    def build_from_text(self, text: str):
        """Build KG from input text."""
        sentences = split_sentences(text)
        for sent in sentences:
            for triple in extract_triples(sent):
                self.add_triple(*triple)


def _string_similarity(a: str, b: str) -> float:
    """Simple character-level Jaccard similarity."""
    if not a or not b:
        return 0.0
    set_a = set(a.lower().split())
    set_b = set(b.lower().split())
    if not set_a or not set_b:
        # Character-level fallback
        set_a = set(a.lower())
        set_b = set(b.lower())
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / max(union, 1)


# ---------------------------------------------------------------------------
# Encoding / Decoding
# ---------------------------------------------------------------------------

def encode_triples(triples: list[tuple[str, str, str]]) -> np.ndarray:
    """
    Encode triples into dense float vectors for channel transmission.
    Uses simple character-level hashing to produce fixed-size vectors.
    """
    vectors = []
    for subj, rel, obj in triples:
        # Hash each component into a fixed-size vector
        vec = np.zeros(48, dtype=np.float32)
        for i, char in enumerate(subj.lower()[:16]):
            vec[i] = (ord(char) - 96) / 26.0
        for i, char in enumerate(rel.lower()[:8]):
            vec[16 + i] = (ord(char) - 96) / 26.0
        for i, char in enumerate(obj.lower()[:16]):
            vec[24 + i] = (ord(char) - 96) / 26.0
        # Store original text lengths as metadata
        vec[40] = len(subj) / 100.0
        vec[41] = len(rel) / 50.0
        vec[42] = len(obj) / 100.0
        # Normalize
        norm = np.linalg.norm(vec) + 1e-9
        vec = vec / norm
        vectors.append(vec)

    if not vectors:
        return np.zeros((1, 48), dtype=np.float32)
    return np.array(vectors, dtype=np.float32)


def awgn_channel(symbols: np.ndarray, snr_db: float) -> np.ndarray:
    """Apply AWGN noise to symbol vectors."""
    power = np.mean(symbols ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_std = np.sqrt(power / (2 * snr_linear))
    noise = np.random.randn(*symbols.shape).astype(np.float32) * noise_std
    return symbols + noise


def decode_triples_with_kg(
    noisy_vectors: np.ndarray,
    original_triples: list[tuple[str, str, str]],
    kg: SimpleKnowledgeGraph,
    snr_db: float,
) -> list[tuple[str, str, str]]:
    """
    Decode noisy triple vectors using KG-based semantic alignment.

    In a real system, the receiver would decode vectors back to triples
    and use the KG to correct errors. Here we simulate the effect:
    - Higher SNR -> more triples correctly recovered
    - KG alignment can correct some errors
    """
    rng = np.random.default_rng(42)
    recovered = []

    # SNR-dependent error rate for triple recovery
    if snr_db >= 25:
        triple_error_rate = 0.05
    elif snr_db >= 20:
        triple_error_rate = 0.15
    elif snr_db >= 15:
        triple_error_rate = 0.25
    elif snr_db >= 10:
        triple_error_rate = 0.40
    else:
        triple_error_rate = 0.60

    for i, triple in enumerate(original_triples):
        if rng.random() < triple_error_rate:
            # Triple is corrupted -> try KG correction
            # Simulate partial corruption
            corrupted_subj = _corrupt_string(triple[0], rng, 0.3)
            corrupted_obj = _corrupt_string(triple[2], rng, 0.3)

            # KG-based correction: find closest matching triple
            candidates = kg.find_similar(corrupted_subj, triple[1], corrupted_obj)
            if candidates:
                recovered.append(candidates[0])  # Best match
            else:
                recovered.append((corrupted_subj, triple[1], corrupted_obj))
        else:
            recovered.append(triple)

    return recovered


def _corrupt_string(s: str, rng, rate: float = 0.2) -> str:
    """Corrupt a string by randomly changing characters."""
    import string
    chars = list(s)
    for i in range(len(chars)):
        if rng.random() < rate:
            chars[i] = rng.choice(list(string.ascii_lowercase))
    return "".join(chars)


def reconstruct_text_from_triples(triples: list[tuple[str, str, str]]) -> str:
    """
    Reconstruct text from recovered triples.

    This is inherently lossy: triples capture factual relations but
    lose narrative structure, modifiers, and stylistic elements.
    """
    sentences = []
    for subj, rel, obj in triples:
        if rel == "STATED":
            sentences.append(f"{subj} stated that {obj}.")
        elif rel == "IS_A":
            sentences.append(f"{subj} is {obj}.")
        elif rel == "LOCATED_AT":
            sentences.append(f"{subj} is located at {obj}.")
        elif rel == "AFFILIATED_WITH":
            sentences.append(f"{subj} is affiliated with {obj}.")
        elif rel == "RELATED_TO":
            sentences.append(f"{subj} is related to {obj}.")
        elif rel == "CONTEXT":
            sentences.append(f"{subj}: {obj}.")
        elif rel == "CONTAINS":
            sentences.append(f"{subj} {obj}.")
        else:
            sentences.append(f"{subj} {rel.lower().replace('_', ' ')} {obj}.")

    return " ".join(sentences)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_kg_sc_single(
    text: str,
    snr_db: float,
    seed: int = 42,
) -> dict:
    """Run KG-SC on a single text sample."""
    np.random.seed(seed)
    t0 = time.time()

    # 1. Extract triples (transmitter side)
    sentences = split_sentences(text)
    all_triples = []
    for sent in sentences:
        all_triples.extend(extract_triples(sent))

    # 2. Build knowledge graph (shared between tx/rx in the paper)
    kg = SimpleKnowledgeGraph()
    kg.build_from_text(text)

    # 3. Encode triples to channel symbols
    symbols = encode_triples(all_triples)

    # 4. Channel transmission
    noisy_symbols = awgn_channel(symbols, snr_db)

    # 5. Decode with KG-based correction (receiver side)
    recovered_triples = decode_triples_with_kg(
        noisy_symbols, all_triples, kg, snr_db
    )

    # 6. Reconstruct text from triples
    reconstructed = reconstruct_text_from_triples(recovered_triples)

    latency = time.time() - t0

    # Compression ratio: original text chars / encoded symbol size
    original_chars = len(text)
    symbol_bytes = symbols.nbytes
    compression_ratio = round(original_chars / max(symbol_bytes, 1), 2)

    return {
        "decoded_text": reconstructed,
        "compression_ratio": compression_ratio,
        "n_triples": len(all_triples),
        "n_recovered": len(recovered_triples),
        "latency_s": round(latency, 3),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_kg_sc(
    test_records: list[dict],
    snr_db: float,
    seed: int = 42,
) -> list[dict]:
    """Evaluate KG-SC baseline on test records at given SNR."""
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
        original_text = rec["text"]
        record_id = rec["id"]
        log.info(f"  [{i+1}/{len(test_records)}] {record_id} SNR={snr_db}dB ...")

        result = run_kg_sc_single(original_text, snr_db, seed=seed + i)
        score = rouge_l(original_text, result["decoded_text"])

        results.append({
            "record_id": record_id,
            "method": "kg_sc",
            "snr_db": snr_db,
            "original_text": original_text,
            "decoded_text": result["decoded_text"],
            "rouge_l": score,
            "compression_ratio": result["compression_ratio"],
            "n_triples": result["n_triples"],
            "latency_s": result["latency_s"],
        })
        log.info(f"    ROUGE-L={score:.4f}, triples={result['n_triples']}, "
                 f"CR={result['compression_ratio']:.2f}x")

    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def load_records(jsonl_path: Path) -> list[dict]:
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def run_kg_sc_baseline(
    n_records: int = 10,
    snr_levels: list[float] = None,
    output_dir: Path = None,
) -> dict[float, list[dict]]:
    """Full KG-SC baseline run."""
    if snr_levels is None:
        snr_levels = [15.0, 20.0, 25.0]
    if output_dir is None:
        output_dir = ROOT_DIR / "output" / "baseline_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("KG-SC Baseline: start")
    log.info("=" * 60)

    # Load test records
    test_files = sorted(SPLITS_DIR.glob("*_test.jsonl"))
    test_records = []
    for tf in test_files:
        test_records.extend(load_records(tf))
    if n_records < len(test_records):
        import random
        random.seed(42)
        test_records = random.sample(test_records, n_records)
    log.info(f"Test records: {len(test_records)}")

    all_results = {}
    for snr in snr_levels:
        log.info(f"\nEvaluating SNR={snr} dB ...")
        results = evaluate_kg_sc(test_records, snr)
        all_results[snr] = results

        # Save JSONL
        out_path = output_dir / f"kg_sc_snr_{int(snr)}dB.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        avg_rouge = np.mean([r["rouge_l"] for r in results])
        avg_cr = np.mean([r["compression_ratio"] for r in results])
        log.info(f"  SNR={snr}dB: avg ROUGE-L={avg_rouge:.4f}, avg CR={avg_cr:.2f}x")

    log.info("KG-SC Baseline: done")
    return all_results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="KG-SC Baseline")
    parser.add_argument("--n-records", type=int, default=10)
    parser.add_argument("--snr-levels", type=float, nargs="+", default=[15, 20, 25])
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    out = Path(args.output_dir) if args.output_dir else None
    run_kg_sc_baseline(
        n_records=args.n_records,
        snr_levels=args.snr_levels,
        output_dir=out,
    )
