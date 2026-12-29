import base64
import argparse
import io
import json
import os
import shutil
import tempfile
import time
import zipfile
from math import ceil
from pathlib import Path
from openai import OpenAI
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

CONFIG_PATH = Path(__file__).parent / "config.json"
with CONFIG_PATH.open(encoding="utf-8") as config_file:
    CONFIG = json.load(config_file)

client = OpenAI(base_url=CONFIG["engine_url"], api_key=CONFIG["api_key"])
MODEL = CONFIG["model"]
TARGET_LANGUAGE = CONFIG["target_language"]
READING_DIRECTION = CONFIG["reading_direction"]


def load_prompt(value):
    return "\n".join(value) if isinstance(value, list) else value


SYSTEM_PROMPT = load_prompt(CONFIG["system_prompt"]).replace(
    "{target_language}", TARGET_LANGUAGE
).replace("{reading_direction}", READING_DIRECTION)
PROMPT = load_prompt(CONFIG["prompt"]).replace("{target_language}", TARGET_LANGUAGE)

PORTRAIT_WIDTH = 1640   # Single portrait page
LANDSCAPE_WIDTH = 2360  # Double-page spread
VLM_INPUT_SIZE = 1024           # Square input size for Qwen3-VL
#FONT_PATH = "arial.ttf"         # Replace with a comic font (e.g. WildWords.ttf / Komika.ttf)
FONT_PATH = str(Path(__file__).parent / "fonts" / "animeace2_reg.otf") # Comic font included in the project


def resize_for_ipad(img: Image.Image) -> Image.Image:
    w, h = img.size
    # Use the iPad landscape width for horizontal (double-page) images
    target_width = LANDSCAPE_WIDTH if w >= h else PORTRAIT_WIDTH
    
    if w == target_width:
        return img
    ratio = target_width / float(w)
    target_height = int(h * ratio)
    return img.resize((target_width, target_height), Image.Resampling.LANCZOS)

def encode_for_vlm(img: Image.Image, size: int = VLM_INPUT_SIZE) -> str:
    img_sq = img.resize((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img_sq.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def wrap_and_fit_text(draw: ImageDraw.ImageDraw, text: str, box_w: int, box_h: int, font_path: str):
    """Find the largest font size that fits the text inside the box."""
    padding = 8
    max_w = max(10, box_w - padding * 2)
    max_h = max(10, box_h - padding * 2)

    for font_size in range(44, 11, -2):
        font = ImageFont.truetype(font_path, size=font_size)
        words = text.split()
        lines = []
        current_line = []

        for word in words:
            test_line = " ".join(current_line + [word])
            bbox = draw.textbbox((0, 0), test_line, font=font)
            if (bbox[2] - bbox[0]) <= max_w:
                current_line.append(word)
            else:
                if current_line:
                    lines.append(" ".join(current_line))
                    current_line = [word]
                else:
                    lines.append(word)
        if current_line:
            lines.append(" ".join(current_line))

        wrapped_text = "\n".join(lines)
        text_bbox = draw.multiline_textbbox((0, 0), wrapped_text, font=font, align="center", spacing=4)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]

        if text_w <= max_w and text_h <= max_h:
            return wrapped_text, font, text_w, text_h

    # Fall back to the smallest font size
    font = ImageFont.truetype(font_path, size=12)
    return text, font, max_w, max_h


def scale_polygon(points: object, width: int, height: int) -> list[tuple[int, int]] | None:
    if not isinstance(points, list) or len(points) < 3:
        return None

    scaled_points = []
    for point in points:
        if (
            not isinstance(point, list)
            or len(point) != 2
            or any(not isinstance(coordinate, (int, float)) for coordinate in point)
            or any(not 0 <= coordinate <= 1000 for coordinate in point)
        ):
            return None
        x, y = point
        scaled_points.append((int(x / 1000 * width), int(y / 1000 * height)))
    return scaled_points


def process_image(image_path: Path, output_path: Path):
    raw_img = Image.open(image_path).convert("RGB")
    
    # 1. Resize the page to the iPad 10 Retina resolution
    ipad_img = resize_for_ipad(raw_img)
    orig_w, orig_h = ipad_img.size

    # 2. Create a reduced square copy for Qwen3-VL
    b64_img = encode_for_vlm(ipad_img)

    response = client.chat.completions.create(
        model=MODEL,
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                ],
            },
        ],
    )

    raw_json = response.choices[0].message.content.strip()
    if raw_json.startswith("```"):
        raw_json = raw_json.split("\n", 1)[1].rsplit("```", 1)[0]

    try:
        balloons = json.loads(raw_json)
    except json.JSONDecodeError:
        # If no text is found or parsing fails, save the resized page
        ipad_img.save(output_path, format="JPEG", quality=92, optimize=True)
        return

    draw = ImageDraw.Draw(ipad_img)

    for b in balloons:
        translation = b.get("translation")
        original_text = b.get("original_text")
        if "bbox_2d" not in b or not isinstance(translation, str) or not translation.strip():
            continue
        if isinstance(original_text, str) and (
            " ".join(original_text.split()).casefold()
            == " ".join(translation.split()).casefold()
        ):
            continue
        x1, y1, x2, y2 = b["bbox_2d"]
        px1 = int(x1 / 1000 * orig_w)
        py1 = int(y1 / 1000 * orig_h)
        px2 = int(x2 / 1000 * orig_w)
        py2 = int(y2 / 1000 * orig_h)

        box_w = px2 - px1
        box_h = py2 - py1
        if box_w < 15 or box_h < 15:
            continue

        bubble_polygon = scale_polygon(b.get("bubble_polygon"), orig_w, orig_h)
        fill_margin = max(2, round(min(box_w, box_h) * 0.05))
        feather_radius = max(1.0, min(box_w, box_h) * 0.01)
        padding = fill_margin + ceil(feather_radius * 3)
        fill_x1 = max(0, px1 - padding)
        fill_y1 = max(0, py1 - padding)
        fill_x2 = min(orig_w, px2 + padding)
        fill_y2 = min(orig_h, py2 + padding)
        fill_mask = Image.new("L", (fill_x2 - fill_x1, fill_y2 - fill_y1), 0)
        mask_draw = ImageDraw.Draw(fill_mask)
        if bubble_polygon is None:
            mask_draw.rectangle(
                (px1 - fill_x1, py1 - fill_y1, px2 - fill_x1, py2 - fill_y1),
                fill=255,
            )
        else:
            mask_draw.polygon(
                [(x - fill_x1, y - fill_y1) for x, y in bubble_polygon],
                fill=255,
            )
        if fill_mask.getbbox() is None:
            continue
        fill_mask = fill_mask.filter(ImageFilter.GaussianBlur(fill_margin * 0.7))
        fill_mask = fill_mask.point(lambda value: 255 if value >= 16 else 0)
        feathered_mask = fill_mask.filter(ImageFilter.GaussianBlur(feather_radius))
        fill_mask = ImageChops.lighter(fill_mask, feathered_mask)

        # Fit and center the translated text inside the box
        wrapped_text, font, text_w, text_h = wrap_and_fit_text(draw, translation, box_w, box_h, FONT_PATH)
        text_x = px1 - fill_x1 + (box_w - text_w) // 2
        text_y = py1 - fill_y1 + (box_h - text_h) // 2
        bubble_region = ipad_img.crop((fill_x1, fill_y1, fill_x2, fill_y2))
        bubble_region.paste("white", mask=fill_mask)
        region_draw = ImageDraw.Draw(bubble_region)
        region_draw.multiline_text(
            (text_x, text_y),
            wrapped_text,
            fill="black",
            font=font,
            align="center",
            spacing=4,
        )
        ipad_img.paste(bubble_region, (fill_x1, fill_y1))

    ipad_img.save(output_path, format="JPEG", quality=92, optimize=True)

def translate_cbz(cbz_path: str, output_directory: Path):
    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
    page_times = []
    try:
        with tempfile.TemporaryDirectory() as tmp_in:
            with zipfile.ZipFile(cbz_path, "r") as zf:
                zf.extractall(tmp_in)

            images = sorted([
                p for p in Path(tmp_in).rglob("*")
                if p.suffix.lower() in valid_exts and not p.name.startswith(".")
            ])

            for idx, img_path in enumerate(images, 1):
                print(f"[{idx}/{len(images)}] Traduzione {img_path.name}...")
                out_file = output_directory / f"{idx:04d}.jpg"
                started_at = time.perf_counter()
                try:
                    process_image(img_path, out_file)
                except Exception:
                    elapsed = time.perf_counter() - started_at
                    page_times.append(elapsed)
                    print(f"[{idx}/{len(images)}] Tempo pagina: {elapsed:.2f} s (errore)")
                    raise
                elapsed = time.perf_counter() - started_at
                page_times.append(elapsed)
                print(f"[{idx}/{len(images)}] Tempo pagina: {elapsed:.2f} s")

    finally:
        if page_times:
            total_time = sum(page_times)
            average_time = total_time / len(page_times)
            print(
                f"Recap: {len(page_times)} pagine tentate | "
                f"media: {average_time:.2f} s/pagina | "
                f"totale: {total_time:.2f} s"
            )
        else:
            print("Recap: nessuna pagina tradotta.")

def get_output_path(input_path: Path, output_path: Path | None = None) -> Path:
    if output_path is not None:
        return output_path
    return input_path.with_name(f"{input_path.stem} [{TARGET_LANGUAGE}]{input_path.suffix}")


def translate_to_output(input_path: Path, output_path: Path) -> None:
    with tempfile.TemporaryDirectory(
        dir=output_path.parent,
        prefix=f".{output_path.stem}.pages.",
    ) as temporary_directory:
        temporary_pages = Path(temporary_directory)
        print(f"Directory temporanea delle pagine: {temporary_pages}")
        translate_cbz(str(input_path), temporary_pages)

        with tempfile.NamedTemporaryFile(
            dir=output_path.parent,
            prefix=f".{output_path.stem}.",
            suffix=f".tmp{output_path.suffix}",
            delete=False,
        ) as temp_file:
            temporary_archive = Path(temp_file.name)

        try:
            print("Compressione del CBZ...")
            with zipfile.ZipFile(temporary_archive, "w", zipfile.ZIP_DEFLATED) as zf_out:
                for out_img in sorted(temporary_pages.glob("*.jpg")):
                    zf_out.write(out_img, arcname=out_img.name)
            os.replace(temporary_archive, output_path)
        finally:
            temporary_archive.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Translate the pages of a CBZ archive.")
    parser.add_argument("input", type=Path, help="CBZ archive to translate")
    parser.add_argument("output", type=Path, nargs="?", help="Destination CBZ archive")
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="replace the input file only after successful generation",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"input file does not exist: {args.input}")

    if args.in_place:
        if args.output is not None:
            parser.error("--in-place must be used without an output file")
        output_path = args.input
    else:
        output_path = get_output_path(args.input, args.output)
        if args.input.resolve() == output_path.resolve():
            parser.error("input and output must differ unless --in-place is specified")

    try:
        translate_to_output(args.input, output_path)
    except Exception as error:
        parser.exit(1, f"Translation failed: {error}\n")

    print(f"Done! Saved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
