"""
normalize_data.py
-----------------
Converts raw JSONL files (CNN/DailyMail and arXiv) into a unified
canonical schema and saves them to data/normalized/.

Unified record schema:
{
    "id":                str,      # unique record id
    "source":            str,      # "cnn_dailymail" | "arxiv"
    "hf_split":          str|null, # original HF split ("train"/"validation"/"test")
    "text":              str,      # main body text to transmit
    "reference_summary": str|null, # gold reference (highlights for CNN, title for arXiv)
    "word_count":        int,
    "char_count":        int,
    "token_count":       int,      # using tiktoken gpt2 encoding
    "metadata":          dict      # source-specific extra fields
}
"""

import json
import logging
import re
from pathlib import Path

import tiktoken
import yaml
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).parent
BASE_DIR   = SCRIPT_DIR.parent
CFG_PATH   = BASE_DIR / "configs" / "builder_config.yaml"


def load_config() -> dict:
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)


def get_encoder(encoding_name: str):
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:
        log.warning("tiktoken encoding '%s' not found, falling back to 'cl100k_base'.", encoding_name)
        return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str, encoder) -> int:
    return len(encoder.encode(text))


def count_words(text: str) -> int:
    return len(text.split())


def clean_whitespace(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ── DailyMail normalization ───────────────────────────────────────────────────

def normalize_dailymail(cfg: dict, encoder) -> int:
    raw_path = BASE_DIR / cfg["paths"]["raw_dailymail"] / "dailymail.jsonl"
    norm_dir = BASE_DIR / cfg["paths"]["normalized"]
    norm_dir.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        log.warning("DailyMail raw file not found: %s", raw_path)
        return 0

    out_path = norm_dir / "dailymail.jsonl"
    total    = 0

    with open(raw_path, encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8") as fout:

        log.info("Normalizing DailyMail stories …")
        for i, line in enumerate(tqdm(fin, desc="DailyMail")):
            raw = json.loads(line)

            text    = clean_whitespace(raw.get("article", ""))
            summary = clean_whitespace(raw.get("highlights", ""))

            if not text:
                continue

            record = {
                "id":                f"dm-{i:06d}",
                "source":            "dailymail",
                "hf_split":          None,
                "text":              text,
                "reference_summary": summary if summary else None,
                "word_count":        count_words(text),
                "char_count":        len(text),
                "token_count":       count_tokens(text, encoder),
                "metadata": {
                    "story_id": raw.get("id", ""),
                },
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            total += 1

    log.info("DailyMail normalized → %d records → %s", total, out_path)
    return total


# ── arXiv normalization ───────────────────────────────────────────────────────

def normalize_arxiv(cfg: dict, encoder) -> int:
    raw_path = BASE_DIR / cfg["paths"]["raw_arxiv"] / "arxiv_abstracts.jsonl"
    norm_dir = BASE_DIR / cfg["paths"]["normalized"]
    norm_dir.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        log.warning("arXiv raw file not found: %s", raw_path)
        return 0

    out_path = norm_dir / "arxiv.jsonl"
    total    = 0

    with open(raw_path, encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8") as fout:

        log.info("Normalizing arXiv abstracts …")
        for i, line in enumerate(tqdm(fin, desc="arXiv")):
            raw = json.loads(line)

            text  = clean_whitespace(raw.get("abstract", ""))
            title = clean_whitespace(raw.get("title", ""))

            if not text:
                continue

            record = {
                "id":                f"arxiv-{i:06d}",
                "source":            "arxiv",
                "hf_split":          None,
                "text":              text,
                "reference_summary": title if title else None,
                "word_count":        count_words(text),
                "char_count":        len(text),
                "token_count":       count_tokens(text, encoder),
                "metadata": {
                    "arxiv_id":    raw.get("id", ""),
                    "title":       title,
                    "authors":     raw.get("authors", []),
                    "categories":  raw.get("categories", []),
                    "published":   raw.get("published", ""),
                    "doi":         raw.get("doi", ""),
                    "primary_cat": raw.get("primary_cat", ""),
                },
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            total += 1

    log.info("arXiv normalized → %d records → %s", total, out_path)
    return total


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    cfg     = load_config()
    enc_name = cfg["normalize"].get("tokenizer", "gpt2")
    encoder = get_encoder(enc_name)

    dm_total    = normalize_dailymail(cfg, encoder)
    arxiv_total = normalize_arxiv(cfg, encoder)

    log.info("normalize_data.py finished. DailyMail: %d | arXiv: %d | Total: %d",
             dm_total, arxiv_total, dm_total + arxiv_total)


if __name__ == "__main__":
    main()
