#!/usr/bin/env python3
"""
端到端示例：读取 txt / markdown 文档 -> 生成 PDF 与分页图像 -> 提取视觉 token
-> 运行 OCR -> 评估压缩比与准确率。
"""

import argparse
import difflib
import re
import sys
from pathlib import Path
from typing import Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
from transformers import AutoTokenizer

from scripts import extract_visual_tokens as evt
from scripts.runtime_utils import configure_torch_runtime
from scripts.run_visual_tokens import load_deepseek_model
from scripts.text_to_image import render_text_to_image

REF_TAG_PATTERN = re.compile(r"<\|ref\|>.*?<\|/det\|>", re.DOTALL)
REPEATED_SENTENCE_PATTERN = re.compile(r"([^\.\!\?]+[\.\!\?])", re.UNICODE)


def parse_args():
    parser = argparse.ArgumentParser(description="Run semantic communication test with a txt/markdown document.")
    parser.add_argument("--document-file", "--story-file", dest="document_file", required=True, help="源文档 txt/markdown 文件")
    parser.add_argument("--model-path", required=True, help="DeepSeek-OCR 模型目录或 HF 名称")
    parser.add_argument("--prompt", default="<image>\n<|grounding|>Convert the document to markdown.", help="OCR 提示词（需包含 <image>）")
    parser.add_argument("--image-output", default="output/document_page.png", help="渲染后的分页图片路径（建议 PNG）")
    parser.add_argument("--pdf-output", default="output/document_input.pdf", help="排版后的 PDF 输出路径")
    parser.add_argument("--token-output", default="output/document_tokens.pt", help="视觉 token 输出文件")
    parser.add_argument("--decoded-output", default="output/document_decoded.txt", help="识别结果保存路径")
    parser.add_argument("--base-size", type=int, default=640, help="全局视角尺寸")
    parser.add_argument("--image-size", type=int, default=640, help="局部裁剪尺寸")
    parser.add_argument("--crop-mode", action="store_true", help="是否启用动态裁剪")
    parser.add_argument("--canvas-width", type=int, default=1654, help="渲染图片宽度")
    parser.add_argument("--canvas-height", type=int, default=2339, help="渲染图片高度")
    parser.add_argument("--page-dpi", type=int, default=200, help="文档渲染 DPI")
    parser.add_argument("--margin", type=int, default=80, help="文字边距")
    parser.add_argument("--columns", type=int, default=1, help="列数")
    parser.add_argument("--column-gap", type=int, default=40, help="列间距")
    parser.add_argument("--font-size", type=int, default=30, help="字体大小")
    parser.add_argument("--font-path", default=None, help="可选字体文件路径（控制排版 / 中文支持）")
    parser.add_argument("--line-spacing", type=int, default=10, help="行间距")
    parser.add_argument("--paragraph-indent", type=int, default=0, help="首行缩进像素（基于 200 DPI）")
    parser.add_argument("--paragraph-spacing", type=int, default=None, help="段后间距像素（留空则自动）")
    parser.add_argument("--align", choices=["left", "justify"], default="justify", help="排版对齐方式")
    parser.add_argument(
        "--paper-size",
        choices=["a4_portrait", "a4_landscape", "letter_portrait", "letter_landscape"],
        default="a4_portrait",
        help="使用预设纸张尺寸（会覆盖 canvas 宽高）",
    )
    parser.add_argument("--max-new-tokens", type=int, default=1500)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--stop-str", default="<｜end▁of▁sentence｜>", help="输出截断字符串")
    parser.add_argument("--device", default=None, help="运行设备")
    parser.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto")
    return parser.parse_args()


def get_device(user_choice: str | None):
    if user_choice:
        return torch.device(user_choice)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_dtype(choice: str, device: torch.device):
    if choice == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    if choice == "bfloat16":
        return torch.bfloat16
    if choice == "float16":
        return torch.float16
    return torch.float32


def validate_local_model_path(model_path: str):
    path = Path(model_path)
    if not path.is_dir():
        return
    if any(path.glob("*.safetensors")):
        return
    if (path / "model.safetensors.index.json").exists():
        raise FileNotFoundError(
            "本地模型目录缺少权重文件（例如 `model-00001-of-000001.safetensors`）。"
            "请先下载完整 DeepSeek-OCR 权重，或直接使用 `--model-path deepseek-ai/DeepSeek-OCR` 让 transformers 自动拉取。"
        )


def build_payload(prepared: dict, visual_tokens: torch.Tensor, dtype: torch.dtype, args) -> dict:
    return {
        "visual_tokens": visual_tokens.cpu(),
        "input_ids": prepared["input_ids"],
        "images_seq_mask": prepared["images_seq_mask"],
        "prompt": args.prompt,
        "image_path": prepared.get("image_path", ""),
        "base_size": args.base_size,
        "image_size": args.image_size,
        "crop_mode": args.crop_mode,
        "dtype": str(dtype),
        "model_path": args.model_path,
    }


def clean_detection_tags(text: str) -> str:
    def repl(match):
        content = match.group(0)
        inner = re.search(r"<\|ref\|>(.*?)<\|/ref\|>", content, re.DOTALL)
        return f"{inner.group(1).strip()}\n" if inner else ""

    cleaned = REF_TAG_PATTERN.sub(repl, text)
    cleaned = cleaned.replace("<｜end▁of▁sentence｜>", "")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def normalize_for_match(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def truncate_repetition(text: str, max_repeat: int = 2) -> str:
    sentences = re.split(r"(?<=[\.\!\?])\s+", text)
    if not sentences:
        return text

    seen_counts = {}
    output = []
    for sent in sentences:
        stripped = sent.strip()
        if not stripped:
            continue
        key = stripped.lower()
        count = seen_counts.get(key, 0) + 1
        seen_counts[key] = count
        output.append(stripped)
        if count >= max_repeat:
            break

    return " ".join(output).strip()


def run_generation(model, tokenizer, payload, device, args) -> Tuple[str, int]:
    input_ids = payload["input_ids"].unsqueeze(0).to(device)
    mask = payload["images_seq_mask"]
    if mask.dim() == 1:
        mask = mask.unsqueeze(0)
    mask = mask.to(device)
    attention_mask = torch.ones_like(input_ids, device=device)

    visual_tokens = payload["visual_tokens"].to(device)
    if visual_tokens.dtype != model.dtype:
        visual_tokens = visual_tokens.to(model.dtype)

    model.get_model()._cached_visual_tokens = [visual_tokens]
    with torch.no_grad():
        gen_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            images_seq_mask=mask,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
             no_repeat_ngram_size=6,
            use_cache=True,
        )
    model.get_model()._cached_visual_tokens = None

    generated = gen_ids[:, input_ids.shape[1] :]
    text = tokenizer.decode(generated[0], skip_special_tokens=False)
    if args.stop_str:
        idx = text.find(args.stop_str)
        if idx != -1:
            text = text[:idx]
    text = text.strip()
    return text, generated.shape[1]


def main():
    args = parse_args()
    device = get_device(args.device)
    configure_torch_runtime(device)
    dtype = get_dtype(args.dtype, device)

    source_text = Path(args.document_file).read_text(encoding="utf-8").strip()
    image_path = Path(args.image_output)
    image_paths = render_text_to_image(
        source_text,
        image_path,
        canvas_width=args.canvas_width,
        canvas_height=args.canvas_height,
        margin=args.margin,
        columns=args.columns,
        column_gap=args.column_gap,
        font_size=args.font_size,
        font_path=args.font_path,
        line_spacing=args.line_spacing,
        paragraph_indent=args.paragraph_indent,
        paragraph_spacing=args.paragraph_spacing,
        paper_size=args.paper_size,
        align=args.align,
        dpi=args.page_dpi,
        output_pdf=args.pdf_output or None,
    )
    print(f"[document_eval] 共生成 {len(image_paths)} 张分页图片：")
    for path in image_paths:
        print(f"  - {path}")
    if args.pdf_output:
        print(f"[document_eval] PDF 已保存：{args.pdf_output}")

    validate_local_model_path(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = load_deepseek_model(args.model_path, dtype)
    model.to(device)
    model.eval()

    payload_pages = []
    decoded_pages = []
    decoded_plain_pages = []
    visual_token_total = 0
    text_token_total = 0

    for idx, img_path in enumerate(image_paths, start=1):
        image = evt.load_image(str(img_path))
        prepared = evt.prepare_inputs(
            tokenizer=tokenizer,
            prompt=args.prompt,
            image=image,
            base_size=args.base_size,
            image_size=args.image_size,
            crop_mode=args.crop_mode,
            dtype=dtype,
        )
        prepared["image_path"] = str(img_path)

        images = [(prepared["images"][0][0].to(device), prepared["images"][0][1].to(device))]
        visual_tokens = evt.compute_visual_tokens(
            model=model.get_model(),
            images=images,
            images_spatial_crop=prepared["images_spatial_crop"],
            device=device,
        )

        payload = build_payload(prepared, visual_tokens, dtype, args)
        payload_pages.append(payload)

        decoded_text, text_token_count = run_generation(model, tokenizer, payload, device, args)
        cleaned_text = truncate_repetition(clean_detection_tags(decoded_text))
        decoded_plain_pages.append(cleaned_text)
        decoded_pages.append(f"[Page {idx}]\n{cleaned_text}")

        visual_token_total += int(visual_tokens.shape[0])
        text_token_total += text_token_count

    token_output_path = Path(args.token_output)
    decoded_output_path = Path(args.decoded_output)
    token_output_path.parent.mkdir(parents=True, exist_ok=True)
    decoded_output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"pages": payload_pages}, token_output_path)
    decoded_output_path.write_text("\n\n".join(decoded_pages), encoding="utf-8")
    print(f"[document_eval] 视觉 token/识别文本已保存：{token_output_path}, {decoded_output_path}")

    compression_ratio = visual_token_total / text_token_total if text_token_total else float("inf")
    expansion_ratio = text_token_total / visual_token_total if visual_token_total else float("inf")

    ref_norm = normalize_for_match(source_text)
    decoded_norm = normalize_for_match("\n".join(decoded_plain_pages))
    similarity = difflib.SequenceMatcher(None, ref_norm, decoded_norm).ratio()

    print("=" * 60)
    print(f"视觉 token 数: {visual_token_total}")
    print(f"文本 token 数: {text_token_total}")
    print(f"压缩比 visual/text: {compression_ratio:.2f}")
    print(f"文本/视觉 倍数: {expansion_ratio:.2f}")
    print(f"归一化字符匹配度: {similarity * 100:.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()

