"""
inference_pipeline.py
---------------------
Implements the Decoder Agent (DeepSeek-OCR) + Verifier Agent (GPT-4-turbo)
closed-loop reliability pipeline.

Pipeline flow:
  x  → render_to_image()  → z   (clean rendered page images)
  z  → channel_noise(SNR) → z̃   (received/noisy page images)
  z̃ → DeepSeek-OCR       → x̂₁  (first reconstruction via visual tokens)
  x̂₁, z̃ → VerifierAgent → verdict₁ (structured JSON, GPT-4-turbo)
  if accepted  → action = "accept_first"
  if rejected  → recovery:
      z̃, feedback → DeepSeek-OCR (recovery prompt) → x̂₂
      x̂₂, z̃ → VerifierAgent → verdict₂
      select max(score₁, score₂) or reject if both < threshold
      action = "accept_revised" | "accept_first" | "reject"

Decoder Agent  = DeepSeek-OCR (local vision-language model)
Verifier Agent = GPT-4-turbo  (OpenAI-compatible API, vision capable)
"""

import base64
import io
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Optional

import openai
import torch
from PIL import Image
from transformers import AutoTokenizer

import scripts.extract_visual_tokens as evt
from scripts.channel_model import apply_channel_noise, snr_channel_params
from scripts.run_visual_tokens import load_deepseek_model
from scripts.runtime_utils import configure_torch_runtime
from scripts.text_to_image import render_text_to_image

log = logging.getLogger(__name__)

_REF_TAG_PATTERN = re.compile(r"<\|ref\|>.*?<\|/det\|>", re.DOTALL)


# ── DeepSeek-OCR Decoder wrapper ───────────────────────────────────────────────

@dataclass
class DeepSeekDecoder:
    """Holds a loaded DeepSeek-OCR model and its generation configuration."""
    model: Any
    tokenizer: Any
    device: torch.device
    dtype: torch.dtype
    prompt: str = "<image>\n<|grounding|>Convert the document to markdown."
    base_size: int = 640
    image_size: int = 640
    crop_mode: bool = True
    max_new_tokens: int = 1024
    temperature: float = 0.0
    top_p: float = 1.0
    stop_str: str = "<｜end▁of▁sentence｜>"


def load_decoder(cfg: dict) -> DeepSeekDecoder:
    """Load DeepSeek-OCR model and return a DeepSeekDecoder instance.

    Parameters
    ----------
    cfg : Dict with keys: model_path, and optionally prompt, base_size, image_size,
          crop_mode, max_new_tokens, temperature, top_p, stop_str, device, dtype.
    """
    model_path = cfg["model_path"]
    device_str = cfg.get("device")
    dtype_str  = cfg.get("dtype", "auto")

    device = (torch.device(device_str) if device_str
              else torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    configure_torch_runtime(device)

    if dtype_str == "auto":
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    elif dtype_str == "bfloat16":
        dtype = torch.bfloat16
    elif dtype_str == "float16":
        dtype = torch.float16
    else:
        dtype = torch.float32

    log.info("Loading DeepSeek-OCR from %s (dtype=%s device=%s)…", model_path, dtype, device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = load_deepseek_model(model_path, dtype)
    model.to(device)
    model.eval()
    log.info("DeepSeek-OCR loaded.")

    return DeepSeekDecoder(
        model=model,
        tokenizer=tokenizer,
        device=device,
        dtype=dtype,
        prompt=cfg.get("prompt", "<image>\n<|grounding|>Convert the document to markdown."),
        base_size=cfg.get("base_size", 640),
        image_size=cfg.get("image_size", 640),
        crop_mode=cfg.get("crop_mode", True),
        max_new_tokens=cfg.get("max_new_tokens", 1024),
        temperature=cfg.get("temperature", 0.0),
        top_p=cfg.get("top_p", 1.0),
        stop_str=cfg.get("stop_str", "<｜end▁of▁sentence｜>"),
    )


# ── Prompts ────────────────────────────────────────────────────────────────────

_DECODER_INITIAL_PROMPT = "<image>\n<|grounding|>Convert the document to markdown."

_DECODER_RECOVERY_PROMPT_TEMPLATE = (
    "<image>\n<|grounding|>Convert the document to markdown. "
    "A previous attempt had these issues: {error_tags}. "
    "Specific advice: {advice}. "
    "Please correct those issues in this transcription."
)

_VERIFIER_PROMPT_TEMPLATE = (
    "You are a Verifier Agent for a semantic communication system. "
    "Your job is to evaluate the quality of a decoded text that was "
    "reconstructed by an OCR decoder from a noisy channel.\n\n"
    "In this communication system the receiver does NOT have access to the "
    "original transmitted image — only the decoded text is available for "
    "verification. Evaluate the text based on its internal quality.\n\n"
    "The decoded text is:\n"
    "---\n{decoded_text}\n---\n\n"
    "Evaluate the decoded text on FOUR dimensions, then give an overall verdict.\n"
    "Respond with ONLY a valid JSON object (no markdown fences) with these exact fields:\n"
    '{{\n'
    '  "accept": <true|false>,\n'
    '  "score": <float 0.0–1.0>,\n'
    '  "consistency_score": <float 0.0–1.0>,\n'
    '  "completeness_score": <float 0.0–1.0>,\n'
    '  "faithfulness_score": <float 0.0–1.0>,\n'
    '  "readability_score": <float 0.0–1.0>,\n'
    '  "error_tags": <list of strings from: missing_detail, hallucination_risk, '
    'truncated, garbled_text, missing_section, none>,\n'
    '  "revision_advice": <list of 1–3 concise strings>,\n'
    '  "reason": <one-sentence summary>\n'
    '}}\n\n'
    'Scoring guide:\n'
    '  consistency_score : is the text internally consistent and logically coherent?\n'
    '  completeness_score: does the text appear complete (no abrupt truncation or missing sections)?\n'
    '  faithfulness_score: does the text look like authentic content (no garbled OCR artifacts or hallucinations)?\n'
    '  readability_score : is the output well-structured, grammatical, and readable?\n'
    '  score             : overall weighted mean of the four sub-scores.\n'
    '  accept            : true if score >= 0.60 and no critical errors.'
)


# ── Internal helpers ───────────────────────────────────────────────────────────

def _clean_ocr_output(text: str) -> str:
    """Remove DeepSeek-OCR detection/ref tags and normalise whitespace."""
    def _repl(m):
        inner = re.search(r"<\|ref\|>(.*?)<\|/ref\|>", m.group(0), re.DOTALL)
        return f"{inner.group(1).strip()}\n" if inner else ""
    cleaned = _REF_TAG_PATTERN.sub(_repl, text)
    cleaned = cleaned.replace("<｜end▁of▁sentence｜>", "")
    return re.sub(r"\s+", " ", cleaned).strip()


def _prepare_and_extract_tokens(
    decoder: DeepSeekDecoder,
    image: Image.Image,
    prompt: str,
) -> tuple[dict, torch.Tensor]:
    """Run vision encoder on *image* with *prompt*; return (prepared, visual_tokens_cpu)."""
    prepared = evt.prepare_inputs(
        tokenizer=decoder.tokenizer,
        prompt=prompt,
        image=image,
        base_size=decoder.base_size,
        image_size=decoder.image_size,
        crop_mode=decoder.crop_mode,
        dtype=decoder.dtype,
    )
    images = [(
        prepared["images"][0][0].to(decoder.device),
        prepared["images"][0][1].to(decoder.device),
    )]
    visual_tokens = evt.compute_visual_tokens(
        model=decoder.model.get_model(),
        images=images,
        images_spatial_crop=prepared["images_spatial_crop"],
        device=decoder.device,
    )
    return prepared, visual_tokens.cpu()


def _generate_from_tokens(
    decoder: DeepSeekDecoder,
    prepared: dict,
    visual_tokens: torch.Tensor,  # CPU tensor, moved to device inside
) -> str:
    """LLM generation from pre-computed visual tokens + tokenised prompt."""
    input_ids = prepared["input_ids"].unsqueeze(0).to(decoder.device)
    mask = prepared["images_seq_mask"]
    if mask.dim() == 1:
        mask = mask.unsqueeze(0)
    mask = mask.to(decoder.device)
    attention_mask = torch.ones_like(input_ids, device=decoder.device)

    vt = visual_tokens.to(decoder.device)
    if vt.dtype != decoder.model.dtype:
        vt = vt.to(decoder.model.dtype)

    decoder.model.get_model()._cached_visual_tokens = [vt]
    try:
        with torch.no_grad():
            gen_ids = decoder.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                images_seq_mask=mask,
                max_new_tokens=decoder.max_new_tokens,
                temperature=decoder.temperature,
                top_p=decoder.top_p,
                eos_token_id=decoder.tokenizer.eos_token_id,
                pad_token_id=decoder.tokenizer.eos_token_id,
                no_repeat_ngram_size=6,
                use_cache=True,
            )
    finally:
        decoder.model.get_model()._cached_visual_tokens = None

    generated = gen_ids[:, input_ids.shape[1]:]
    text = decoder.tokenizer.decode(generated[0], skip_special_tokens=False)
    if decoder.stop_str:
        idx = text.find(decoder.stop_str)
        if idx != -1:
            text = text[:idx]
    return _clean_ocr_output(text.strip())


# ── Decoder Agent (DeepSeek-OCR) ──────────────────────────────────────────────

def decoder_agent_initial(
    decoder: DeepSeekDecoder,
    noisy_images: list[Image.Image],
) -> tuple[str, list[Optional[torch.Tensor]], int]:
    """First-pass decode all pages; return (text, cached_vt_per_page, total_vt_count).

    cached_vt_per_page are CPU tensors reused by decoder_agent_recovery to avoid
    re-running the expensive SAM+CLIP vision encoder.
    """
    page_texts: list[str] = []
    cached_vt: list[Optional[torch.Tensor]] = []
    total_vt = 0

    for idx, page_img in enumerate(noisy_images):
        try:
            prepared, vt = _prepare_and_extract_tokens(decoder, page_img, _DECODER_INITIAL_PROMPT)
            text = _generate_from_tokens(decoder, prepared, vt)
            page_texts.append(text)
            cached_vt.append(vt)
            total_vt += int(vt.shape[0])
            log.debug("Initial decode page %d: %d chars", idx + 1, len(text))
        except Exception as exc:
            log.warning("Initial decode page %d failed: %s", idx + 1, exc)
            page_texts.append("")
            cached_vt.append(None)

    decoded_text = "\n\n".join(t for t in page_texts if t)
    return decoded_text, cached_vt, total_vt


def decoder_agent_recovery(
    decoder: DeepSeekDecoder,
    noisy_images: list[Image.Image],
    cached_vt: list[Optional[torch.Tensor]],
    prev_verdict: dict,
) -> str:
    """Recovery decode: reuse cached visual tokens; only re-tokenise the recovery prompt.

    The SAM+CLIP visual tokens depend only on the image, not the text prompt, so they
    can be computed once and reused for any number of generation passes.
    """
    error_tags = ", ".join(prev_verdict.get("error_tags", [])) or "none"
    advice_list = prev_verdict.get("revision_advice", [])
    advice = "; ".join(advice_list) if advice_list else "Improve overall accuracy."

    recovery_prompt = _DECODER_RECOVERY_PROMPT_TEMPLATE.format(
        error_tags=error_tags,
        advice=advice,
    )

    page_texts: list[str] = []
    for idx, (page_img, vt) in enumerate(zip(noisy_images, cached_vt)):
        try:
            # Cheap: re-tokenise recovery prompt (text only, no vision re-encoding)
            prepared = evt.prepare_inputs(
                tokenizer=decoder.tokenizer,
                prompt=recovery_prompt,
                image=page_img,
                base_size=decoder.base_size,
                image_size=decoder.image_size,
                crop_mode=decoder.crop_mode,
                dtype=decoder.dtype,
            )
            # If cached VT not available (first-pass failed), recompute from image
            if vt is None:
                images = [(
                    prepared["images"][0][0].to(decoder.device),
                    prepared["images"][0][1].to(decoder.device),
                )]
                vt = evt.compute_visual_tokens(
                    model=decoder.model.get_model(),
                    images=images,
                    images_spatial_crop=prepared["images_spatial_crop"],
                    device=decoder.device,
                ).cpu()

            text = _generate_from_tokens(decoder, prepared, vt)
            page_texts.append(text)
            log.debug("Recovery decode page %d: %d chars", idx + 1, len(text))
        except Exception as exc:
            log.warning("Recovery decode page %d failed: %s", idx + 1, exc)
            page_texts.append("")

    return "\n\n".join(t for t in page_texts if t)


# ── Verifier Agent (GPT-4-turbo) ──────────────────────────────────────────────

def _image_to_base64(image: Image.Image, fmt: str = "JPEG", quality: int = 88) -> str:
    buf = io.BytesIO()
    image.save(buf, format=fmt, quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _build_vision_message(text_prompt: str, image: Image.Image) -> list[dict]:
    b64 = _image_to_base64(image)
    return [{"role": "user", "content": [
        {"type": "text",      "text": text_prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ]}]


def _call_llm(
    client: openai.OpenAI,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    retries: int,
    retry_delay: float,
) -> Optional[str]:
    for attempt in range(1, retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages,
                max_tokens=max_tokens, temperature=temperature,
            )
            return resp.choices[0].message.content.strip()
        except Exception as exc:
            log.warning("Verifier call attempt %d/%d failed: %s", attempt, retries, exc)
            if attempt < retries:
                time.sleep(retry_delay)
    return None


def _parse_verifier_json(raw: Optional[str]) -> dict:
    if not raw:
        return _empty_verdict("LLM call failed")
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1]) if len(lines) > 2 else text
    try:
        data = json.loads(text)
        for key, default in [
            ("accept", False), ("score", 0.0),
            ("consistency_score", 0.0), ("completeness_score", 0.0),
            ("faithfulness_score", 0.0), ("readability_score", 0.0),
            ("error_tags", []), ("revision_advice", []), ("reason", ""),
        ]:
            data.setdefault(key, default)
        return data
    except json.JSONDecodeError:
        log.debug("Verifier JSON parse failed: %r", raw[:200])
        return _empty_verdict("JSON parse error")


def _empty_verdict(reason: str = "") -> dict:
    return {
        "accept": False, "score": 0.0,
        "consistency_score": 0.0, "completeness_score": 0.0,
        "faithfulness_score": 0.0, "readability_score": 0.0,
        "error_tags": ["garbled_text"],
        "revision_advice": ["Unable to verify; assume poor quality."],
        "reason": reason or "Verification failed.",
    }


def verifier_agent(
    client: openai.OpenAI,
    model: str,
    received_image: Optional[Image.Image],
    decoded_text: str,
    max_tokens: int,
    temperature: float,
    retries: int,
    retry_delay: float,
) -> dict:
    """Evaluate decoded_text quality; return structured JSON verdict.

    In this communication model the verifier operates at the receiver side
    and does NOT have access to the transmitted image — only the decoded
    text is available for quality assessment.
    """
    truncated = decoded_text[:2000] if decoded_text else "(empty)"
    prompt = _VERIFIER_PROMPT_TEMPLATE.format(decoded_text=truncated)
    messages = [{"role": "user", "content": prompt}]
    raw = _call_llm(client, model, messages, max_tokens, temperature, retries, retry_delay)
    return _parse_verifier_json(raw)


# ── Full pipeline ──────────────────────────────────────────────────────────────

def run_inference(
    record: dict,
    snr_db: float,
    decoder: DeepSeekDecoder,
    verifier_client: openai.OpenAI,
    cfg: dict,
    tmp_dir: Optional[Path] = None,
    record_seed: int = 0,
) -> dict:
    """
    Run the full Decoder (DeepSeek-OCR) + Verifier (GPT-4-turbo) pipeline for one record.

    Parameters
    ----------
    record         : Dict with at least "id", "text", "source".
    snr_db         : Channel SNR in dB.
    decoder        : DeepSeekDecoder — local model, loaded once and shared across records.
    verifier_client: OpenAI client for the GPT-4-turbo Verifier Agent.
    cfg            : Pipeline config dict.  Keys:
                       verifier_model, max_tokens, temperature,
                       retries, retry_delay, accept_threshold, reject_threshold, render.
    tmp_dir        : Directory for temp image files; TemporaryDirectory used if None.
    record_seed    : Seed for reproducible per-record channel noise.

    Returns
    -------
    dict with keys: record_id, source, snr_db, channel_params, action,
                    decoded_1 (decoder-only baseline), decoded_final (+ verifier),
                    scores_1, scores_2, n_api_calls, render_tokens.
    """
    verifier_model = cfg.get("verifier_model", cfg.get("model", "gpt-4-turbo"))
    max_tokens     = cfg.get("max_tokens",       512)
    temperature    = cfg.get("temperature",      0.0)
    retries        = cfg.get("retries",          3)
    retry_delay    = cfg.get("retry_delay",      5.0)
    accept_thr     = cfg.get("accept_threshold", 0.65)
    reject_thr     = cfg.get("reject_threshold", 0.40)
    render_cfg     = cfg.get("render",           {})

    text = record.get("text", "")
    n_api_calls = 0
    # Count original text tokens for compression ratio
    n_text_tokens = len(decoder.tokenizer.encode(text))

    ctx      = TemporaryDirectory() if tmp_dir is None else None
    work_dir = Path(ctx.name) if ctx else tmp_dir

    try:
        # ── Step 1: Render text to paginated images (z) ───────────────────────
        base_img_path = work_dir / "clean_page.png"
        image_paths = render_text_to_image(
            text,
            base_img_path,
            paper_size=render_cfg.get("paper_size", "a4_portrait"),
            font_size=render_cfg.get("font_size",   30),
            margin=render_cfg.get("margin",         70),
            line_spacing=render_cfg.get("line_spacing", 10),
            dpi=render_cfg.get("page_dpi",          200),
            align=render_cfg.get("align",           "justify"),
        )
        clean_images = [Image.open(p).convert("RGB") for p in image_paths]

        # ── Step 2: Apply channel noise (z̃) ──────────────────────────────────
        noisy_images = [
            apply_channel_noise(img, snr_db, seed=record_seed + i)
            for i, img in enumerate(clean_images)
        ]
        channel_params = snr_channel_params(snr_db)

        # Use first page as the representative image for the Verifier
        verifier_image = noisy_images[0]

        # ── Step 3: Decoder Agent — initial decode (DeepSeek-OCR) ─────────────
        decoded_1, cached_vt, n_visual_tokens = decoder_agent_initial(decoder, noisy_images)

        # ── Step 4: Verifier Agent — first verdict (GPT-4-turbo) ─────────────
        verdict_1 = verifier_agent(
            verifier_client, verifier_model, verifier_image, decoded_1,
            max_tokens, temperature, retries, retry_delay,
        )
        n_api_calls += 1
        score_1 = float(verdict_1.get("score", 0.0))

        # ── Step 5: First-pass decision ───────────────────────────────────────
        first_pass_ok = verdict_1.get("accept", False) and score_1 >= accept_thr
        catastrophic  = score_1 < reject_thr and not verdict_1.get("accept", False)

        if first_pass_ok:
            return _result(
                record, snr_db, channel_params, "accept_first",
                decoded_1, decoded_1, verdict_1, None, n_api_calls,
                n_visual_tokens, n_text_tokens,
            )

        # ── Step 6: Recovery decode — DeepSeek-OCR with verifier feedback ─────
        # Visual tokens are reused from Step 3; only re-tokenise the recovery prompt.
        decoded_2 = decoder_agent_recovery(decoder, noisy_images, cached_vt, verdict_1)
        if not decoded_2.strip():
            decoded_2 = decoded_1  # safeguard: don't replace with empty

        # ── Step 7: Verifier Agent — second verdict (GPT-4-turbo) ────────────
        verdict_2 = verifier_agent(
            verifier_client, verifier_model, verifier_image, decoded_2,
            max_tokens, temperature, retries, retry_delay,
        )
        n_api_calls += 1
        score_2 = float(verdict_2.get("score", 0.0))

        # ── Step 8: Final selection ───────────────────────────────────────────
        best_v2_ok = score_2 > score_1

        if catastrophic and score_2 < reject_thr:
            action, final_text = "reject", ""
        elif best_v2_ok:
            action, final_text = "accept_revised", decoded_2
        else:
            action, final_text = "accept_first", decoded_1

        return _result(
            record, snr_db, channel_params, action,
            final_text, decoded_1, verdict_1, verdict_2, n_api_calls,
            n_visual_tokens, n_text_tokens,
        )

    finally:
        if ctx:
            ctx.cleanup()


def _result(
    record: dict,
    snr_db: float,
    channel_params: dict,
    action: str,
    decoded_final: str,
    decoded_1: str,
    scores_1: dict,
    scores_2: Optional[dict],
    n_api_calls: int,
    render_tokens: int,
    text_tokens: int,
) -> dict:
    compression_ratio = round(text_tokens / render_tokens, 2) if render_tokens > 0 else 0.0
    return {
        "record_id":      record.get("id", ""),
        "source":         record.get("source", ""),
        "original_text":  record.get("text", ""),
        "snr_db":         snr_db,
        "channel_params": channel_params,
        "action":         action,
        "decoded_1":      decoded_1,      # raw DeepSeek-OCR output (decoder-only baseline)
        "decoded_final":  decoded_final,  # output after verifier-guided polishing
        "scores_1":       scores_1,
        "scores_2":       scores_2,
        "n_api_calls":    n_api_calls,
        "text_tokens":    text_tokens,     # original text token count (direct LLM encoding)
        "render_tokens":  render_tokens,   # visual token count (image-based encoding)
        "compression_ratio": compression_ratio,  # text_tokens / visual_tokens
    }
