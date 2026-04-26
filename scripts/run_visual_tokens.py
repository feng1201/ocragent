#!/usr/bin/env python3
"""
Run DeepSeek-OCR generation starting from precomputed visual token embeddings.

This script loads the .pt payload produced by `extract_visual_tokens.py`,
reconstructs the mixed text/vision embeddings, and feeds them to the LLM for
text generation. No image re-encoding is required.
"""

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any, Dict

import torch
from transformers import AutoModel, AutoTokenizer

from scripts.runtime_utils import configure_torch_runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate OCR text from saved DeepSeek visual tokens.")
    parser.add_argument("--model-path", required=True, help="Path or HF repo id for DeepSeek-OCR.")
    parser.add_argument("--visual-token-file", required=True, help="Path to .pt produced by extract_visual_tokens.py.")
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="Maximum tokens to generate.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=1.0, help="Top-p nucleus sampling.")
    parser.add_argument("--stop-str", default="<｜end▁of▁sentence｜>", help="String to trim at the end.")
    parser.add_argument("--output-text", default="", help="Optional file to write the decoded text.")
    parser.add_argument("--print-output", action="store_true", help="Print decoded text to stdout.")
    parser.add_argument("--device", default=None, help="Device to run on (default: auto).")
    parser.add_argument(
        "--dtype",
        choices=["auto", "bfloat16", "float16", "float32"],
        default="auto",
        help="Model dtype.",
    )
    parser.add_argument("--save-metadata", default="", help="Optional json file to dump generation metadata.")
    return parser.parse_args()


def _import_local_deepseek_module(model_dir: Path):
    module_key = f"deepseek_local_{abs(hash(model_dir)) & 0xFFFFFFFF:x}"
    module_name = f"{module_key}.modeling_deepseekocr"
    if module_name in sys.modules:
        return sys.modules[module_name]

    package = types.ModuleType(module_key)
    package.__path__ = [str(model_dir)]
    sys.modules[module_key] = package

    spec = importlib.util.spec_from_file_location(
        module_name,
        model_dir / "modeling_deepseekocr.py",
        submodule_search_locations=None,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load modeling_deepseekocr.py from {model_dir}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_deepseek_model(model_path: str, dtype: torch.dtype):
    path = Path(model_path)
    if path.is_dir():
        module = _import_local_deepseek_module(path)
        model_cls = getattr(module, "DeepseekOCRForCausalLM", None)
        if model_cls is None:
            raise RuntimeError("DeepseekOCRForCausalLM not found in local repository.")
        return model_cls.from_pretrained(
            path,
            torch_dtype=dtype,
            use_safetensors=True,
        )

    return AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=dtype,
        use_safetensors=True,
    )


def load_payload(path: str) -> Dict[str, Any]:
    data = torch.load(path, map_location="cpu")
    required = ["visual_tokens", "input_ids", "images_seq_mask"]
    for key in required:
        if key not in data:
            raise KeyError(f"{key} missing from {path}")
    return data


def main():
    args = parse_args()
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_torch_runtime(device)

    if args.dtype == "auto":
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    elif args.dtype == "bfloat16":
        dtype = torch.bfloat16
    elif args.dtype == "float16":
        dtype = torch.float16
    else:
        dtype = torch.float32

    payload = load_payload(args.visual_token_file)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = load_deepseek_model(args.model_path, dtype)
    model.to(device)
    model.eval()

    input_ids = payload["input_ids"].unsqueeze(0).to(device)
    mask = payload["images_seq_mask"]
    if mask.dim() == 1:
        mask = mask.unsqueeze(0)
    mask = mask.to(device)
    visual_tokens = payload["visual_tokens"].to(device)
    if visual_tokens.dtype != model.dtype:
        visual_tokens = visual_tokens.to(model.dtype)

    attention_mask = torch.ones_like(input_ids, device=device)
    # Cache visual tokens on the vision-language model so the next forward pass can reuse them.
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
            use_cache=True,
        )
    model.get_model()._cached_visual_tokens = None

    # Discard prefix (matches length of input_ids)
    generated = gen_ids[:, input_ids.shape[1] :]
    text = tokenizer.decode(generated[0], skip_special_tokens=False)
    stop_str = args.stop_str
    if stop_str and text.endswith(stop_str):
        text = text[: -len(stop_str)]
    text = text.strip()

    visual_token_count = int(visual_tokens.shape[0])
    text_token_count = int(generated.shape[1])
    token_delta = text_token_count - visual_token_count
    if text_token_count > 0:
        compression_ratio = visual_token_count / text_token_count
    else:
        compression_ratio = float("inf")

    if token_delta >= 0:
        saving_msg = f"视觉 token 少 {token_delta} 个"
    else:
        saving_msg = f"视觉 token 多 {abs(token_delta)} 个"

    print(
        f"[semantic stats] 视觉 token: {visual_token_count}, 文本 token: {text_token_count}, "
        f"{saving_msg}，压缩比(visual/text): {compression_ratio:.2f}"
    )

    if args.print_output or not args.output_text:
        print(text)

    if args.output_text:
        Path(args.output_text).write_text(text, encoding="utf-8")

    if args.save_metadata:
        meta = {
            "input_length": int(input_ids.shape[1]),
            "generated_length": int(generated.shape[1]),
            "visual_token_count": int(visual_tokens.shape[0]),
            "prompt": payload.get("prompt", ""),
            "image_path": payload.get("image_path", ""),
        }
        Path(args.save_metadata).write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

