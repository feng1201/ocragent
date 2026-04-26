#!/usr/bin/env python3
"""
Render a text document into paginated page images and optionally assemble them
into a PDF for OCR / semantic communication experiments.
"""

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

try:
    import fitz
except ImportError:  # pragma: no cover - optional until PDF export is used.
    fitz = None


PAPER_SIZES_INCHES = {
    "a4_portrait": (8.27, 11.69),
    "a4_landscape": (11.69, 8.27),
    "letter_portrait": (8.5, 11.0),
    "letter_landscape": (11.0, 8.5),
}
DEFAULT_RENDER_DPI = 200
HEADING_PUNCTUATION = tuple(".!?;:,。！？；：，、")


@dataclass
class LineLayout:
    text: str
    font: ImageFont.ImageFont
    line_height: int
    align: str
    x_offset: int
    target_width: int


@dataclass
class BlockLayout:
    lines: list[LineLayout]
    before_space: int
    after_space: int

    @property
    def total_height(self) -> int:
        return self.before_space + self.after_space + sum(line.line_height for line in self.lines)


@dataclass
class RenderedDocument:
    pages: list[Image.Image]
    page_width_points: float
    page_height_points: float


def _load_font(size: int, font_path: str | None = None) -> ImageFont.ImageFont:
    candidates = []
    if font_path:
        candidates.append(font_path)
    candidates.extend(
        [
            "DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _text_width(font: ImageFont.ImageFont, text: str) -> float:
    if not text:
        return 0.0
    if hasattr(font, "getlength"):
        return float(font.getlength(text))
    bbox = font.getbbox(text)
    return float(bbox[2] - bbox[0])


def _line_height(font: ImageFont.ImageFont, line_spacing: int) -> int:
    try:
        ascent, descent = font.getmetrics()
        return ascent + descent + line_spacing
    except AttributeError:
        bbox = font.getbbox("Ag")
        return (bbox[3] - bbox[1]) + line_spacing


def _scaled_value(value: int | None, scale: float) -> int | None:
    if value is None:
        return None
    if value == 0:
        return 0
    return max(1, int(round(value * scale)))


def _split_blocks(text: str) -> list[list[str]]:
    blocks: list[list[str]] = []
    current: list[str] = []
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    for raw_line in normalized.split("\n"):
        if raw_line.strip():
            current.append(raw_line.rstrip())
            continue
        if current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


def _is_heading_block(lines: list[str]) -> bool:
    if len(lines) != 1:
        return False
    text = lines[0].strip()
    if not text:
        return False
    if text.startswith("#"):
        return True
    return len(text) <= 80 and len(text.split()) <= 10 and not text.endswith(HEADING_PUNCTUATION)


def _normalize_block_text(lines: list[str], is_heading: bool) -> str:
    cleaned_lines = [line.strip() for line in lines if line.strip()]
    if not cleaned_lines:
        return ""
    if is_heading:
        first = cleaned_lines[0].lstrip("#").strip()
        if len(cleaned_lines) == 1:
            return first
        return " ".join([first, *cleaned_lines[1:]]).strip()
    return re.sub(r"\s+", " ", " ".join(cleaned_lines)).strip()


def _split_token_once(token: str, font: ImageFont.ImageFont, max_width: int) -> tuple[str, str]:
    current = ""
    for idx, char in enumerate(token):
        candidate = current + char
        if current and _text_width(font, candidate) > max_width:
            return current, token[idx:]
        current = candidate
    return token, ""


def _wrap_word_text(text: str, font: ImageFont.ImageFont, first_width: int, other_width: int) -> list[str]:
    words = text.split()
    if not words:
        return []

    lines: list[str] = []
    current_words: list[str] = []
    idx = 0

    while idx < len(words):
        width_limit = max(24, first_width if not lines else other_width)
        word = words[idx]
        candidate = word if not current_words else f"{' '.join(current_words)} {word}"
        if _text_width(font, candidate) <= width_limit:
            current_words.append(word)
            idx += 1
            continue

        if current_words:
            lines.append(" ".join(current_words))
            current_words = []
            continue

        piece, remainder = _split_token_once(word, font, width_limit)
        lines.append(piece)
        if remainder:
            words[idx] = remainder
        else:
            idx += 1

    if current_words:
        lines.append(" ".join(current_words))

    return lines


def _wrap_character_text(text: str, font: ImageFont.ImageFont, first_width: int, other_width: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for char in text:
        width_limit = max(24, first_width if not lines else other_width)
        candidate = current + char
        if current and _text_width(font, candidate) > width_limit:
            lines.append(current)
            current = char
            continue
        current = candidate
    if current:
        lines.append(current)
    return lines


def _wrap_text_for_block(
    text: str,
    font: ImageFont.ImageFont,
    column_width: int,
    align: str,
    first_line_indent: int,
    line_spacing: int,
) -> list[LineLayout]:
    first_width = max(24, column_width - first_line_indent)
    other_width = max(24, column_width)
    raw_lines = (
        _wrap_word_text(text, font, first_width, other_width)
        if " " in text
        else _wrap_character_text(text, font, first_width, other_width)
    )
    height = _line_height(font, line_spacing)

    wrapped_lines: list[LineLayout] = []
    for idx, line_text in enumerate(raw_lines):
        indent = first_line_indent if idx == 0 else 0
        line_align = align
        if align == "justify":
            is_last = idx == len(raw_lines) - 1
            if is_last or len(line_text.split()) <= 1:
                line_align = "left"
        wrapped_lines.append(
            LineLayout(
                text=line_text,
                font=font,
                line_height=height,
                align=line_align,
                x_offset=indent,
                target_width=max(24, column_width - indent),
            )
        )
    return wrapped_lines


def _build_blocks(
    text: str,
    body_font: ImageFont.ImageFont,
    heading_font: ImageFont.ImageFont,
    column_width: int,
    align: str,
    line_spacing: int,
    paragraph_spacing: int,
    paragraph_indent: int,
) -> list[BlockLayout]:
    blocks: list[BlockLayout] = []
    for raw_block in _split_blocks(text):
        is_heading = _is_heading_block(raw_block)
        block_text = _normalize_block_text(raw_block, is_heading=is_heading)
        if not block_text:
            continue
        font = heading_font if is_heading else body_font
        block_align = "center" if is_heading else align
        first_line_indent = 0 if is_heading else paragraph_indent
        lines = _wrap_text_for_block(
            block_text,
            font=font,
            column_width=column_width,
            align=block_align,
            first_line_indent=first_line_indent,
            line_spacing=line_spacing,
        )
        before_space = paragraph_spacing // 2 if is_heading and blocks else 0
        heading_gap = max(paragraph_spacing, _line_height(font, line_spacing))
        after_space = heading_gap if is_heading else paragraph_spacing
        blocks.append(BlockLayout(lines=lines, before_space=before_space, after_space=after_space))
    return blocks


def _estimate_page_height(blocks: list[BlockLayout], margin: int, columns: int, min_height: int) -> int:
    content_height = sum(block.total_height for block in blocks) or min_height
    per_column = math.ceil(content_height / max(1, columns))
    return max(min_height, margin * 2 + per_column)


def _draw_line(draw, text, x, y, font, color, target_width, align):
    if align == "center":
        x += max(0.0, (target_width - _text_width(font, text)) / 2.0)
        draw.text((x, y), text, fill=color, font=font)
        return

    if align != "justify":
        draw.text((x, y), text, fill=color, font=font)
        return

    words = text.split()
    if len(words) <= 1:
        draw.text((x, y), text, fill=color, font=font)
        return

    words_width = sum(_text_width(font, word) for word in words)
    space_slots = len(words) - 1
    remaining = target_width - words_width
    if remaining <= 0:
        draw.text((x, y), text, fill=color, font=font)
        return

    space_width = remaining / space_slots
    cursor = x
    for idx, word in enumerate(words):
        draw.text((cursor, y), word, fill=color, font=font)
        cursor += _text_width(font, word)
        if idx < space_slots:
            cursor += space_width


def _new_page(size: tuple[int, int], background) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", size, color=background)
    return image, ImageDraw.Draw(image)


def _page_output_path(output_path: Path, page_idx: int) -> Path:
    if page_idx == 1:
        return output_path
    return output_path.with_name(f"{output_path.stem}_page{page_idx}{output_path.suffix}")


def _save_pdf_from_images(
    image_paths: list[Path],
    pdf_path: Path,
    page_width_points: float,
    page_height_points: float,
) -> Path:
    if fitz is None:
        raise RuntimeError("PyMuPDF is required for PDF export. Install it with `pip install PyMuPDF`.")

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    try:
        for image_path in image_paths:
            page = doc.new_page(width=page_width_points, height=page_height_points)
            page.insert_image(page.rect, filename=str(image_path), keep_proportion=False)
        doc.save(pdf_path)
    finally:
        doc.close()
    return pdf_path


def render_pdf_to_images(pdf_path: str | Path, output_path: str | Path, *, dpi: int = DEFAULT_RENDER_DPI) -> list[Path]:
    if fitz is None:
        raise RuntimeError("PyMuPDF is required for PDF rasterization. Install it with `pip install PyMuPDF`.")

    pdf_path = Path(pdf_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    saved_paths: list[Path] = []
    matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    try:
        for page_idx, page in enumerate(doc, start=1):
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            page_path = _page_output_path(output_path, page_idx)
            pix.save(str(page_path))
            saved_paths.append(page_path)
    finally:
        doc.close()
    return saved_paths


def render_text_to_image(
    text: str,
    output_path: Path,
    *,
    canvas_width: int = 1400,
    canvas_height: int | None = None,
    margin: int = 80,
    font_size: int = 32,
    columns: int = 1,
    column_gap: int = 60,
    line_spacing: int = 12,
    background=(255, 255, 255),
    font_color=(20, 20, 20),
    paper_size: str | None = None,
    align: str = "left",
    dpi: int = DEFAULT_RENDER_DPI,
    font_path: str | None = None,
    paragraph_indent: int = 0,
    paragraph_spacing: int | None = None,
    heading_scale: float = 1.18,
    output_pdf: str | Path | None = None,
):
    columns = max(1, columns)

    layout_scale = 1.0
    if paper_size:
        if paper_size not in PAPER_SIZES_INCHES:
            raise ValueError(
                f"Unsupported paper size '{paper_size}'. Choices: {list(PAPER_SIZES_INCHES.keys())}"
            )
        paper_width_in, paper_height_in = PAPER_SIZES_INCHES[paper_size]
        canvas_width = int(round(paper_width_in * dpi))
        canvas_height = int(round(paper_height_in * dpi))
        page_width_points = paper_width_in * 72.0
        page_height_points = paper_height_in * 72.0
        layout_scale = dpi / DEFAULT_RENDER_DPI
    else:
        page_width_points = canvas_width * 72.0 / dpi
        page_height_points = float(canvas_height * 72.0 / dpi) if canvas_height else 0.0

    margin = _scaled_value(margin, layout_scale) or margin
    column_gap = _scaled_value(column_gap, layout_scale) or column_gap
    font_size = _scaled_value(font_size, layout_scale) or font_size
    line_spacing = _scaled_value(line_spacing, layout_scale) or line_spacing
    paragraph_indent = _scaled_value(paragraph_indent, layout_scale) or paragraph_indent
    paragraph_spacing = _scaled_value(paragraph_spacing, layout_scale) if paragraph_spacing is not None else None

    body_font = _load_font(font_size, font_path=font_path)
    heading_size = max(font_size + 2, int(round(font_size * heading_scale)))
    heading_font = _load_font(heading_size, font_path=font_path)
    default_spacing = max(8, _line_height(body_font, line_spacing) // 2)
    paragraph_spacing = paragraph_spacing if paragraph_spacing is not None else default_spacing

    usable_width = canvas_width - margin * 2 - (columns - 1) * column_gap
    if usable_width <= 0:
        raise ValueError("Margins / column gap leave no room for text.")
    column_width = max(120, int(usable_width // columns))

    blocks = _build_blocks(
        text=text,
        body_font=body_font,
        heading_font=heading_font,
        column_width=column_width,
        align=align,
        line_spacing=line_spacing,
        paragraph_spacing=paragraph_spacing,
        paragraph_indent=paragraph_indent,
    )

    body_min_height = _line_height(body_font, line_spacing) + margin * 2
    if canvas_height is None:
        canvas_height = _estimate_page_height(blocks, margin=margin, columns=columns, min_height=body_min_height)
        page_height_points = canvas_height * 72.0 / dpi

    rendered = _render_pages(
        blocks=blocks,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        page_width_points=page_width_points,
        page_height_points=page_height_points,
        margin=margin,
        columns=columns,
        column_gap=column_gap,
        column_width=column_width,
        background=background,
        font_color=font_color,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for idx, page in enumerate(rendered.pages, start=1):
        page_path = _page_output_path(output_path, idx)
        page.save(page_path, format=_image_format(page_path))
        saved_paths.append(page_path)

    if output_pdf:
        _save_pdf_from_images(
            image_paths=saved_paths,
            pdf_path=Path(output_pdf),
            page_width_points=rendered.page_width_points,
            page_height_points=rendered.page_height_points,
        )

    return saved_paths


def _render_pages(
    *,
    blocks: list[BlockLayout],
    canvas_width: int,
    canvas_height: int,
    page_width_points: float,
    page_height_points: float,
    margin: int,
    columns: int,
    column_gap: int,
    column_width: int,
    background,
    font_color,
) -> RenderedDocument:
    pages: list[Image.Image] = []
    page, draw = _new_page((canvas_width, canvas_height), background)

    current_column = 0
    y = margin
    column_bottom = canvas_height - margin
    column_has_content = False
    column_height = canvas_height - margin * 2

    def advance_column_or_page():
        nonlocal current_column, y, page, draw, column_has_content
        if current_column + 1 < columns:
            current_column += 1
        else:
            pages.append(page)
            page, draw = _new_page((canvas_width, canvas_height), background)
            current_column = 0
        y = margin
        column_has_content = False

    for block_idx, block in enumerate(blocks):
        if column_has_content and block.total_height <= column_height and y + block.total_height > column_bottom:
            advance_column_or_page()

        if column_has_content and block.before_space:
            if y + block.before_space > column_bottom:
                advance_column_or_page()
            else:
                y += block.before_space

        for line in block.lines:
            if y + line.line_height > column_bottom:
                advance_column_or_page()

            x = margin + current_column * (column_width + column_gap) + line.x_offset
            _draw_line(
                draw=draw,
                text=line.text,
                x=x,
                y=y,
                font=line.font,
                color=font_color,
                target_width=line.target_width,
                align=line.align,
            )
            y += line.line_height
            column_has_content = True

        is_last_block = block_idx == len(blocks) - 1
        if not is_last_block and block.after_space:
            if y + block.after_space > column_bottom:
                advance_column_or_page()
            else:
                y += block.after_space

    pages.append(page)
    return RenderedDocument(
        pages=pages,
        page_width_points=page_width_points,
        page_height_points=page_height_points,
    )


def _image_format(path: Path) -> str:
    ext = path.suffix.lower()
    format_map = {
        ".jpg": "JPEG",
        ".jpeg": "JPEG",
        ".png": "PNG",
        ".bmp": "BMP",
        ".gif": "GIF",
        ".tif": "TIFF",
        ".tiff": "TIFF",
    }
    return format_map.get(ext, ext.strip(".").upper())


def parse_args():
    parser = argparse.ArgumentParser(description="Render a txt/markdown file into paginated page images and PDF.")
    parser.add_argument("--text-file", required=True, help="Input txt/markdown file.")
    parser.add_argument("--output", required=True, help="Output page image path (.png/.jpg).")
    parser.add_argument("--pdf-output", default="", help="Optional PDF output path.")
    parser.add_argument("--dpi", type=int, default=DEFAULT_RENDER_DPI, help="Rendering DPI when paper size is used.")
    parser.add_argument("--canvas-width", type=int, default=1400)
    parser.add_argument("--canvas-height", type=int, default=None)
    parser.add_argument("--margin", type=int, default=80)
    parser.add_argument("--columns", type=int, default=1)
    parser.add_argument("--column-gap", type=int, default=60)
    parser.add_argument("--font-size", type=int, default=32)
    parser.add_argument("--font-path", default=None, help="Optional font file for custom layout / CJK support.")
    parser.add_argument("--line-spacing", type=int, default=12)
    parser.add_argument("--paragraph-indent", type=int, default=0)
    parser.add_argument("--paragraph-spacing", type=int, default=None)
    parser.add_argument("--align", choices=["left", "justify"], default="left")
    parser.add_argument(
        "--paper-size",
        choices=sorted(PAPER_SIZES_INCHES.keys()),
        help="Preset paper size (overrides canvas width/height).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    text = Path(args.text_file).read_text(encoding="utf-8")
    output_path = Path(args.output)
    paths = render_text_to_image(
        text,
        output_path,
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
        dpi=args.dpi,
        output_pdf=args.pdf_output or None,
    )
    for path in paths:
        print(f"[text_to_image] Saved page image to {path}")
    if args.pdf_output:
        print(f"[text_to_image] Saved PDF to {args.pdf_output}")


if __name__ == "__main__":
    main()
