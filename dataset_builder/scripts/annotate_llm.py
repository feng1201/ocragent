"""
annotate_llm.py
---------------
Calls the configured LLM API to add lightweight semantic metadata
to a sample of records from each source.

Annotation fields added per record:
  - semantic_density_score  (float 1.0–5.0)
  - style_tag               (str: news | academic | narrative)
  - key_claims              (list[str], max 5)
  - quality_filter_pass     (bool)

Only a configurable sample is annotated to manage API cost.
Records that have already been annotated are skipped (resumable).
"""

import json
import logging
import random
import time
from pathlib import Path

import openai
import yaml
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).parent
BASE_DIR   = SCRIPT_DIR.parent
CFG_PATH   = BASE_DIR / "configs" / "builder_config.yaml"
ANN_CFG    = BASE_DIR / "configs" / "llm_annotation_config.yaml"


def load_config() -> tuple[dict, dict]:
    with open(CFG_PATH)  as f: cfg     = yaml.safe_load(f)
    with open(ANN_CFG)   as f: ann_cfg = yaml.safe_load(f)
    return cfg, ann_cfg


def load_prompt(prompt_file: str) -> str:
    path = BASE_DIR / prompt_file
    with open(path, encoding="utf-8") as f:
        return f.read()


def call_llm(client: openai.OpenAI, model: str, prompt: str,
             temperature: float, max_tokens: int,
             retries: int, retry_delay: int) -> str | None:
    """Call LLM and return raw response string, or None on failure."""
    for attempt in range(1, retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content.strip()
        except Exception as exc:
            log.warning("LLM call failed (attempt %d/%d): %s", attempt, retries, exc)
            if attempt < retries:
                time.sleep(retry_delay)
    return None


def parse_json_response(raw: str | None) -> dict:
    """Parse JSON from LLM response, with graceful fallback."""
    if raw is None:
        return {}
    # Strip markdown code fences if present
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError:
        log.debug("JSON parse failed for: %r", raw[:120])
        return {}


def annotate_record(record: dict, tasks: dict, client: openai.OpenAI,
                    model: str, temp: float, max_tok: int,
                    retries: int, delay: int) -> dict:
    """Add LLM annotation fields to a record dict (in-place). Returns record."""
    text = record.get("text", "")[:3000]  # truncate to avoid token overflow

    for task_name, task_cfg in tasks.items():
        if not task_cfg.get("enabled", True):
            continue

        field = task_cfg["output_field"]
        if field in record:
            continue  # already annotated, skip

        prompt_template = load_prompt(task_cfg["prompt_file"])
        prompt = prompt_template.replace("{text}", text)

        raw = call_llm(client, model, prompt, temp, max_tok, retries, delay)
        parsed = parse_json_response(raw)

        if field in parsed:
            record[field] = parsed[field]
        else:
            record[field] = None  # mark as attempted but failed

    return record


def annotate_file(src_path: Path, dst_path: Path, tasks: dict,
                  client: openai.OpenAI, model: str, temp: float,
                  max_tok: int, retries: int, delay: int,
                  max_annotate: int | None, rpm: int) -> int:
    """Annotate records from src_path, write to dst_path. Returns count."""
    # Load existing annotated records (for resumption)
    existing = {}
    if dst_path.exists():
        with open(dst_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                existing[rec["id"]] = rec

    # Load all source records
    with open(src_path, encoding="utf-8") as f:
        all_records = [json.loads(l) for l in f]

    # Select which records to annotate (random sample)
    to_annotate = [r for r in all_records if r["id"] not in existing]
    if max_annotate and len(to_annotate) > max_annotate:
        random.shuffle(to_annotate)
        to_annotate = to_annotate[:max_annotate]

    log.info("  %s: %d new records to annotate (already done: %d)",
             src_path.name, len(to_annotate), len(existing))

    annotated_new = {}
    min_interval  = 60.0 / rpm

    for rec in tqdm(to_annotate, desc=src_path.stem):
        t0 = time.time()
        rec = annotate_record(rec, tasks, client, model,
                              temp, max_tok, retries, delay)
        annotated_new[rec["id"]] = rec

        elapsed = time.time() - t0
        sleep_time = max(0, min_interval - elapsed)
        if sleep_time > 0:
            time.sleep(sleep_time)

    # Merge with existing and write
    merged = {**existing, **annotated_new}
    # For records NOT annotated at all, copy them without annotation fields
    for rec in all_records:
        if rec["id"] not in merged:
            merged[rec["id"]] = rec

    with open(dst_path, "w", encoding="utf-8") as fout:
        for rec in merged.values():
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return len(annotated_new)


def main() -> None:
    cfg, ann_cfg = load_config()

    random.seed(cfg["project"]["seed"])

    llm_cfg   = ann_cfg["llm"]
    rate_cfg  = ann_cfg["rate_limit"]
    tasks     = ann_cfg["tasks"]
    ann_sample = ann_cfg["annotation"]

    client = openai.OpenAI(
        api_key=llm_cfg["api_key"],
        base_url=llm_cfg["base_url"],
    )

    norm_dir = BASE_DIR / cfg["paths"]["normalized"]
    ann_dir  = BASE_DIR / cfg["paths"]["annotated"]
    ann_dir.mkdir(parents=True, exist_ok=True)

    source_files = {
        "dailymail": norm_dir / "dailymail.jsonl",
        "arxiv":     norm_dir / "arxiv.jsonl",
    }

    for source_name in ann_sample.get("sources", []):
        src_path = source_files.get(source_name)
        if not src_path or not src_path.exists():
            log.warning("Source file not found for '%s', skipping.", source_name)
            continue

        dst_path = ann_dir / src_path.name
        n = annotate_file(
            src_path=src_path,
            dst_path=dst_path,
            tasks=tasks,
            client=client,
            model=llm_cfg["model"],
            temp=llm_cfg["temperature"],
            max_tok=llm_cfg["max_tokens"],
            retries=rate_cfg["retry_attempts"],
            delay=rate_cfg["retry_delay"],
            max_annotate=ann_sample.get("max_annotate_per_source"),
            rpm=rate_cfg["requests_per_minute"],
        )
        log.info("  %s: %d records newly annotated.", source_name, n)

    log.info("annotate_llm.py finished.")


if __name__ == "__main__":
    main()
