#!/usr/bin/env python3
"""
Utility script to extract the visual token embeddings produced by DeepSeek-OCR
before they are injected into the language model.
"""

import argparse
import importlib.util
import json
import math
import sys
import types
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image, ImageOps
from torchvision import transforms
from transformers import AutoModel, AutoTokenizer

from scripts.runtime_utils import configure_torch_runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract and persist DeepSeek-OCR visual tokens for a given image."
    )
    parser.add_argument("--model-path", required=True, help="Path or HF repo id for DeepSeek-OCR.")
    parser.add_argument("--image", required=True, help="Image file to encode.")
    parser.add_argument(
        "--prompt",
        default="<image>\\nFree OCR.",
        help="Prompt that contains at least one <image> placeholder.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output path (.pt) where the visual tokens will be stored.",
    )
    parser.add_argument("--base-size", type=int, default=1024, help="Global view resolution.")
    parser.add_argument("--image-size", type=int, default=640, help="Local crop resolution.")
    parser.add_argument("--device", default=None, help="Device to run on (default: auto).")
    parser.add_argument(
        "--dtype",
        choices=["auto", "bfloat16", "float16", "float32"],
        default="auto",
        help="Computation dtype for vision encoder.",
    )
    parser.add_argument(
        "--save-metadata",
        action="store_true",
        help="Also write a JSON sidecar with a short summary.",
    )
    parser.add_argument(
        "--no-crop",
        dest="crop_mode",
        action="store_false",
        help="Disable dynamic cropping (defaults to enabled).",
    )
    parser.set_defaults(crop_mode=True)
    return parser.parse_args()


def load_image(image_path: str) -> Image.Image:
    image = Image.open(image_path)
    try:
        image = ImageOps.exif_transpose(image)
    except Exception:
        pass
    return image.convert("RGB")


def normalize_transform(mean, std):
    if mean is None and std is None:
        return None
    if mean is None:
        mean = [0.0] * len(std)
    if std is None:
        std = [1.0] * len(mean)
    return transforms.Normalize(mean=mean, std=std)


class BasicImageTransform:
    def __init__(self, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), normalize=True):
        transform_steps = [transforms.ToTensor()]
        norm = normalize_transform(mean, std) if normalize else None
        if norm is not None:
            transform_steps.append(norm)
        self.transform = transforms.Compose(transform_steps)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image)


def find_closest_aspect_ratio(
    aspect_ratio: float, target_ratios: List[Tuple[int, int]], width: int, height: int, image_size: int
) -> Tuple[int, int]:
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image: Image.Image, min_num=2, max_num=4, image_size=640) -> Tuple[List[Image.Image], Tuple[int, int]]:
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = sorted(
        {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if i * j <= max_num and i * j >= min_num
        },
        key=lambda x: x[0] * x[1],
    )
    target_aspect_ratio = find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_width, orig_height, image_size)
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))
    processed_images: List[Image.Image] = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    return processed_images, target_aspect_ratio


def prepare_inputs(
    tokenizer,
    prompt: str,
    image: Image.Image,
    base_size: int,
    image_size: int,
    crop_mode: bool,
    dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    image_token = "<image>"
    if image_token not in prompt:
        raise ValueError("Prompt must contain '<image>' placeholder.")

    text_splits = prompt.split(image_token)
    if len(text_splits) - 1 != 1:
        raise ValueError("This helper currently supports exactly one <image> placeholder.")

    image_transform = BasicImageTransform()
    patch_size = 16
    downsample_ratio = 4
    image_token_id = 128815

    tokenized_str: List[int] = []
    images_seq_mask: List[bool] = []
    images_spatial_crop: List[List[int]] = []
    images_list: List[torch.Tensor] = []
    images_crop_list: List[torch.Tensor] = []

    for text_sep in text_splits[:-1]:
        tokenized_sep = tokenizer.encode(text_sep, add_special_tokens=False)
        tokenized_str.extend(tokenized_sep)
        images_seq_mask.extend([False] * len(tokenized_sep))

        working_image = image.copy()
        if crop_mode:
            if working_image.size[0] <= 640 and working_image.size[1] <= 640:
                crop_ratio = [1, 1]
                images_crop_raw = []
            else:
                images_crop_raw, crop_ratio = dynamic_preprocess(working_image, image_size=image_size)

            global_view = ImageOps.pad(
                working_image, (base_size, base_size), color=tuple(int(x * 255) for x in (0.5, 0.5, 0.5))
            )
            images_list.append(image_transform(global_view).to(dtype))

            width_crop_num, height_crop_num = crop_ratio
            images_spatial_crop.append([width_crop_num, height_crop_num])

            if width_crop_num > 1 or height_crop_num > 1:
                for crop_img in images_crop_raw:
                    images_crop_list.append(image_transform(crop_img).to(dtype))

            num_queries = math.ceil((image_size // patch_size) / downsample_ratio)
            num_queries_base = math.ceil((base_size // patch_size) / downsample_ratio)
            tokenized_image = ([image_token_id] * num_queries_base + [image_token_id]) * num_queries_base
            tokenized_image += [image_token_id]
            if width_crop_num > 1 or height_crop_num > 1:
                tokenized_image += ([image_token_id] * (num_queries * width_crop_num) + [image_token_id]) * (
                    num_queries * height_crop_num
                )
            tokenized_str += tokenized_image
            images_seq_mask += [True] * len(tokenized_image)
        else:
            resized = working_image.resize((image_size, image_size))
            global_view = ImageOps.pad(
                resized, (image_size, image_size), color=tuple(int(x * 255) for x in (0.5, 0.5, 0.5))
            )
            images_list.append(image_transform(global_view).to(dtype))
            width_crop_num, height_crop_num = 1, 1
            images_spatial_crop.append([width_crop_num, height_crop_num])
            num_queries = math.ceil((image_size // patch_size) / downsample_ratio)
            tokenized_image = ([image_token_id] * num_queries + [image_token_id]) * num_queries
            tokenized_image += [image_token_id]
            tokenized_str += tokenized_image
            images_seq_mask += [True] * len(tokenized_image)

    last_tokens = tokenizer.encode(text_splits[-1], add_special_tokens=False)
    tokenized_str.extend(last_tokens)
    images_seq_mask.extend([False] * len(last_tokens))

    bos_id = tokenizer.bos_token_id or 0
    tokenized_str = [bos_id] + tokenized_str
    images_seq_mask = [False] + images_seq_mask

    input_ids = torch.LongTensor(tokenized_str)
    images_seq_mask_tensor = torch.tensor(images_seq_mask, dtype=torch.bool)
    if not images_list:
        raise RuntimeError("No image tensors were created.")

    images_ori = torch.stack(images_list, dim=0)
    if images_crop_list:
        images_crop = torch.stack(images_crop_list, dim=0)
    else:
        images_crop = torch.zeros((1, 3, base_size, base_size), dtype=dtype)

    images_spatial_crop_tensor = torch.tensor(images_spatial_crop, dtype=torch.long)

    return {
        "input_ids": input_ids,
        "images_seq_mask": images_seq_mask_tensor,
        "images_spatial_crop": images_spatial_crop_tensor,
        "images": [(images_crop, images_ori)],
    }


@torch.no_grad()
def compute_visual_tokens(model, images, images_spatial_crop, device: torch.device) -> torch.Tensor:
    sam_model = getattr(model, "sam_model")
    vision_model = getattr(model, "vision_model")
    projector = model.projector
    image_newline = model.image_newline
    view_separator = model.view_seperator

    sam_model.eval()
    vision_model.eval()

    all_tokens: List[torch.Tensor] = []

    for (patches, image_ori), crop_shape in zip(images, images_spatial_crop):
        patches = patches.to(device)
        image_ori = image_ori.to(device)
        crop_shape = crop_shape.tolist()
        width_crop_num, height_crop_num = int(crop_shape[0]), int(crop_shape[1])

        if torch.sum(patches).item() != 0:
            local_features_1 = sam_model(patches)
            local_features_2 = vision_model(patches, local_features_1)
            local_features = torch.cat(
                (local_features_2[:, 1:], local_features_1.flatten(2).permute(0, 2, 1)), dim=-1
            )
            local_features = projector(local_features)

            global_features_1 = sam_model(image_ori)
            global_features_2 = vision_model(image_ori, global_features_1)
            global_features = torch.cat(
                (global_features_2[:, 1:], global_features_1.flatten(2).permute(0, 2, 1)), dim=-1
            )
            global_features = projector(global_features)

            _, hw, n_dim = global_features.shape
            h = w = int(hw ** 0.5)
            _, hw2, n_dim2 = local_features.shape
            h2 = w2 = int(hw2 ** 0.5)

            global_features = global_features.view(h, w, n_dim)
            global_features = torch.cat(
                [global_features, image_newline[None, None, :].expand(h, 1, n_dim)], dim=1
            )
            global_features = global_features.view(-1, n_dim)

            local_features = (
                local_features.view(height_crop_num, width_crop_num, h2, w2, n_dim2)
                .permute(0, 2, 1, 3, 4)
                .reshape(height_crop_num * h2, width_crop_num * w2, n_dim2)
            )
            local_features = torch.cat(
                [local_features, image_newline[None, None, :].expand(height_crop_num * h2, 1, n_dim2)],
                dim=1,
            )
            local_features = local_features.view(-1, n_dim2)

            global_local_features = torch.cat(
                [local_features, global_features, view_separator[None, :]], dim=0
            )
        else:
            global_features_1 = sam_model(image_ori)
            global_features_2 = vision_model(image_ori, global_features_1)
            global_features = torch.cat(
                (global_features_2[:, 1:], global_features_1.flatten(2).permute(0, 2, 1)), dim=-1
            )
            global_features = projector(global_features)

            _, hw, n_dim = global_features.shape
            h = w = int(hw ** 0.5)
            global_features = global_features.view(h, w, n_dim)
            global_features = torch.cat(
                [global_features, image_newline[None, None, :].expand(h, 1, n_dim)], dim=1
            )
            global_features = global_features.view(-1, n_dim)

            global_local_features = torch.cat([global_features, view_separator[None, :]], dim=0)

        all_tokens.append(global_local_features.detach().cpu())

    if not all_tokens:
        raise RuntimeError("No visual tokens were produced.")

    return torch.cat(all_tokens, dim=0)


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

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = load_deepseek_model(args.model_path, dtype)
    model.to(device)
    model.eval()

    image = load_image(args.image)
    prepared = prepare_inputs(
        tokenizer=tokenizer,
        prompt=args.prompt,
        image=image,
        base_size=args.base_size,
        image_size=args.image_size,
        crop_mode=args.crop_mode,
        dtype=dtype,
    )

    visual_tokens = compute_visual_tokens(
        model=model.get_model(),
        images=[(prepared["images"][0][0].to(device), prepared["images"][0][1].to(device))],
        images_spatial_crop=prepared["images_spatial_crop"],
        device=device,
    )

    mask_true_count = prepared["images_seq_mask"].sum().item()
    if visual_tokens.shape[0] != mask_true_count:
        print(
            f"[warn] Visual token count ({visual_tokens.shape[0]}) "
            f"does not match mask cardinality ({mask_true_count}).",
            file=sys.stderr,
        )

    payload = {
        "visual_tokens": visual_tokens,
        "input_ids": prepared["input_ids"],
        "images_seq_mask": prepared["images_seq_mask"],
        "prompt": args.prompt,
        "image_path": args.image,
        "base_size": args.base_size,
        "image_size": args.image_size,
        "crop_mode": args.crop_mode,
        "dtype": str(dtype),
        "model_path": args.model_path,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    print(f"Saved visual tokens to {output_path} ({visual_tokens.shape[0]} tokens).")

    if args.save_metadata:
        meta_path = output_path.with_suffix(output_path.suffix + ".json")
        meta = {
            "visual_token_count": visual_tokens.shape[0],
            "sequence_length": int(prepared["input_ids"].shape[0]),
            "image_seq_mask_true": mask_true_count,
            "model_path": args.model_path,
            "image_path": args.image,
            "prompt": args.prompt,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Wrote metadata to {meta_path}")


if __name__ == "__main__":
    main()

