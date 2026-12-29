import base64
import argparse
import io
import json
import os
import shutil
import tempfile
import time
import zipfile
from math import ceil, isfinite
from pathlib import Path
from openai import APITimeoutError, OpenAI
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
import pyphen

CONFIG_PATH = Path(__file__).parent / "config.json"
with CONFIG_PATH.open(encoding="utf-8") as config_file:
    CONFIG = json.load(config_file)

REQUEST_TIMEOUT_SECONDS = CONFIG.get("request_timeout_seconds", 300)
REQUEST_TIMEOUT_INCREMENT_SECONDS = CONFIG.get(
    "request_timeout_increment_seconds",
    300,
)
MAX_TIMEOUT_RETRIES = CONFIG.get("max_timeout_retries", 3)
for setting_name, timeout_value in (
    ("request_timeout_seconds", REQUEST_TIMEOUT_SECONDS),
    ("request_timeout_increment_seconds", REQUEST_TIMEOUT_INCREMENT_SECONDS),
):
    if (
        not isinstance(timeout_value, (int, float))
        or isinstance(timeout_value, bool)
        or not isfinite(timeout_value)
        or timeout_value <= 0
    ):
        raise ValueError(f"config.json {setting_name} must be a positive number")
if type(MAX_TIMEOUT_RETRIES) is not int or MAX_TIMEOUT_RETRIES < 0:
    raise ValueError("config.json max_timeout_retries must be a non-negative integer")

client = OpenAI(
    base_url=CONFIG["engine_url"],
    api_key=CONFIG["api_key"],
    max_retries=0,
)
MODEL = CONFIG["model"]
TARGET_LANGUAGE = CONFIG["target_language"]
READING_DIRECTION = CONFIG["reading_direction"]
TEMPERATURE = CONFIG.get("temperature", 0.1)
if (
    not isinstance(TEMPERATURE, (int, float))
    or isinstance(TEMPERATURE, bool)
    or not 0 <= TEMPERATURE <= 2
):
    raise ValueError("config.json temperature must be a number between 0 and 2")

REASONING_EFFORTS = {"default", "none", "minimal", "low", "medium", "high", "xhigh", "max"}


def reasoning_request_options(config_key: str) -> dict[str, dict[str, str]]:
    effort = CONFIG.get(config_key, "default")
    if not isinstance(effort, str) or effort not in REASONING_EFFORTS:
        raise ValueError(
            f"config.json {config_key} must be one of {sorted(REASONING_EFFORTS)}"
        )
    return {"extra_body": {"reasoning_effort": effort}} if effort != "default" else {}


TRANSLATION_REASONING_OPTIONS = reasoning_request_options(
    "translation_reasoning_effort"
)
GEOMETRY_REASONING_OPTIONS = reasoning_request_options("geometry_reasoning_effort")


def chat_completion_with_timeout(operation: str, **request_options):
    for retry_number in range(MAX_TIMEOUT_RETRIES + 1):
        timeout = (
            REQUEST_TIMEOUT_SECONDS
            + REQUEST_TIMEOUT_INCREMENT_SECONDS * retry_number
        )
        try:
            return client.chat.completions.create(
                **request_options,
                timeout=timeout,
            )
        except APITimeoutError as error:
            if retry_number == MAX_TIMEOUT_RETRIES:
                raise TimeoutError(
                    f"{operation} timed out after {retry_number + 1} attempt(s); "
                    f"last timeout was {timeout:g} seconds."
                ) from error
            next_timeout = timeout + REQUEST_TIMEOUT_INCREMENT_SECONDS
            print(
                f"{operation} timed out after {timeout:g} seconds; "
                f"retrying with {next_timeout:g} seconds "
                f"({retry_number + 1}/{MAX_TIMEOUT_RETRIES} retries)."
            )


HYPHENATION_LOCALES = {
    "it": "it_IT",
    "it_it": "it_IT",
    "italian": "it_IT",
    "italiano": "it_IT",
}
hyphenation_locale = HYPHENATION_LOCALES.get(TARGET_LANGUAGE.strip().casefold().replace("-", "_"))
HYPHENATOR = pyphen.Pyphen(lang=hyphenation_locale) if hyphenation_locale else None


def load_prompt(value):
    return "\n".join(value) if isinstance(value, list) else value


SYSTEM_PROMPT = load_prompt(CONFIG["system_prompt"]).replace(
    "{target_language}", TARGET_LANGUAGE
).replace("{reading_direction}", READING_DIRECTION)
PROMPT = load_prompt(CONFIG["prompt"]).replace("{target_language}", TARGET_LANGUAGE)
GEOMETRY_PROMPT = (
    load_prompt(CONFIG["geometry_prompt"])
    if "geometry_prompt" in CONFIG
    else None
)
if GEOMETRY_PROMPT is not None and (
    not isinstance(GEOMETRY_PROMPT, str) or not GEOMETRY_PROMPT.strip()
):
    raise ValueError("config.json geometry_prompt must be a non-empty string or list")
PROOFREAD_PROMPT = (
    load_prompt(CONFIG["proofread_prompt"]).replace("{target_language}", TARGET_LANGUAGE)
    if "proofread_prompt" in CONFIG
    else None
)

PORTRAIT_WIDTH = 1640   # Single portrait page
LANDSCAPE_WIDTH = 2360  # Double-page spread
VLM_INPUT_SIZE = 1024           # Square input size for Qwen3-VL
#FONT_PATH = "arial.ttf"         # Replace with a comic font (e.g. WildWords.ttf / Komika.ttf)
FONT_PATH = str(Path(__file__).parent / "fonts" / "animeace2_reg.otf") # Comic font included in the project
TEXT_FIT_INSET_RATIO = 0.05


def text_font_scale(box_width: int, box_height: int) -> float:
    aspect_ratio = box_width / box_height
    return max(0.7, 1 - max(0, 0.95 - aspect_ratio) * 1.5)


def mask_centroid(mask: Image.Image) -> tuple[float, float]:
    sample_width = min(mask.width, 64)
    sample_height = min(mask.height, 64)
    sample = mask.resize(
        (sample_width, sample_height),
        Image.Resampling.BOX,
    )
    pixels = sample.load()
    weight_total = 0
    x_total = 0
    y_total = 0
    for y in range(sample_height):
        for x in range(sample_width):
            weight = pixels[x, y]
            weight_total += weight
            x_total += (x + 0.5) * weight
            y_total += (y + 0.5) * weight
    if weight_total == 0:
        return mask.width / 2, mask.height / 2
    return (
        x_total / weight_total * mask.width / sample_width,
        y_total / weight_total * mask.height / sample_height,
    )


def resize_for_ipad(img: Image.Image) -> Image.Image:
    w, h = img.size
    # Use the iPad landscape width for horizontal (double-page) images
    target_width = LANDSCAPE_WIDTH if w >= h else PORTRAIT_WIDTH
    
    if w == target_width:
        return img
    ratio = target_width / float(w)
    target_height = int(h * ratio)
    return img.resize((target_width, target_height), Image.Resampling.LANCZOS)

def encode_for_vlm(
    img: Image.Image,
    size: int = VLM_INPUT_SIZE,
) -> tuple[str, tuple[int, int, int, int]]:
    scale = min(size / img.width, size / img.height)
    content_width = round(img.width * scale)
    content_height = round(img.height * scale)
    offset_x = (size - content_width) // 2
    offset_y = (size - content_height) // 2
    img_sq = Image.new("RGB", (size, size), "white")
    img_sq.paste(
        img.resize((content_width, content_height), Image.Resampling.LANCZOS),
        (offset_x, offset_y),
    )
    buf = io.BytesIO()
    img_sq.save(buf, format="JPEG", quality=88)
    image_data = base64.b64encode(buf.getvalue()).decode("utf-8")
    return image_data, (offset_x, offset_y, content_width, content_height)


def remap_balloon_coordinates(
    balloon: dict[str, object],
    content_box: tuple[int, int, int, int],
    canvas_size: int = VLM_INPUT_SIZE,
) -> None:
    offset_x, offset_y, content_width, content_height = content_box

    def map_axis(value: int | float, offset: int, extent: int) -> int:
        canvas_position = value * canvas_size / 1000
        return round((canvas_position - offset) * 1000 / extent)

    bbox = balloon.get("bbox_2d")
    if (
        not isinstance(bbox, list)
        or len(bbox) != 4
        or any(type(value) not in (int, float) for value in bbox)
    ):
        balloon.pop("bbox_2d", None)
        return

    x1, y1, x2, y2 = bbox
    mapped_bbox = [
        max(0, min(1000, map_axis(x1, offset_x, content_width))),
        max(0, min(1000, map_axis(y1, offset_y, content_height))),
        max(0, min(1000, map_axis(x2, offset_x, content_width))),
        max(0, min(1000, map_axis(y2, offset_y, content_height))),
    ]
    if mapped_bbox[2] <= mapped_bbox[0] or mapped_bbox[3] <= mapped_bbox[1]:
        balloon.pop("bbox_2d", None)
        return
    balloon["bbox_2d"] = mapped_bbox

    polygon = balloon.get("bubble_polygon")
    if polygon is None:
        return
    if not isinstance(polygon, list) or len(polygon) < 3:
        balloon["bubble_polygon"] = None
        return

    mapped_polygon = []
    for point in polygon:
        if (
            not isinstance(point, list)
            or len(point) != 2
            or any(type(value) not in (int, float) for value in point)
        ):
            balloon["bubble_polygon"] = None
            return
        x, y = point
        mapped_x = max(0, min(1000, map_axis(x, offset_x, content_width)))
        mapped_y = max(0, min(1000, map_axis(y, offset_y, content_height)))
        mapped_polygon.append([mapped_x, mapped_y])
    balloon["bubble_polygon"] = mapped_polygon

def wrap_and_fit_text(draw: ImageDraw.ImageDraw, text: str, box_w: int, box_h: int, font_path: str):
    """Find the largest font size that fits the text inside the box."""
    padding = 8
    max_w = max(10, box_w - padding * 2)
    max_h = max(10, box_h - padding * 2)

    def text_width(value: str, font: ImageFont.FreeTypeFont) -> int:
        bbox = draw.textbbox((0, 0), value, font=font)
        return bbox[2] - bbox[0]

    def split_long_word(word: str, font: ImageFont.FreeTypeFont) -> list[str]:
        if HYPHENATOR is None:
            return [word]

        syllables = HYPHENATOR.inserted(word).split("-")
        if len(syllables) == 1:
            return [word]

        chunks = []
        current = ""
        for index, syllable in enumerate(syllables):
            candidate = current + syllable
            if index < len(syllables) - 1:
                candidate += "-"
            if text_width(candidate, font) <= max_w:
                current += syllable
            elif current:
                chunks.append(f"{current}-")
                current = syllable
                if text_width(current + ("-" if index < len(syllables) - 1 else ""), font) > max_w:
                    return [word]
            else:
                return [word]
        chunks.append(current)
        return chunks

    def wrap_text(font: ImageFont.FreeTypeFont) -> str:
        lines = []
        current_line = ""
        for word in text.split():
            word_width = text_width(word, font)
            if word_width > max_w:
                chunks = split_long_word(word, font)
                if len(chunks) > 1:
                    if current_line:
                        lines.append(current_line)
                        current_line = ""
                    lines.extend(chunks[:-1])
                    current_line = chunks[-1]
                    continue

            candidate = f"{current_line} {word}".strip()
            if current_line and text_width(candidate, font) > max_w:
                lines.append(current_line)
                current_line = word
            else:
                current_line = candidate
        if current_line:
            lines.append(current_line)
        return "\n".join(lines)

    max_font_size = max(8, round(44 * text_font_scale(box_w, box_h)))
    for font_size in range(max_font_size, 7, -2):
        font = ImageFont.truetype(font_path, size=font_size)
        wrapped_text = wrap_text(font)
        text_bbox = draw.multiline_textbbox((0, 0), wrapped_text, font=font, align="center", spacing=4)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]

        if text_w <= max_w and text_h <= max_h:
            return wrapped_text, font, text_w, text_h

    font = ImageFont.truetype(font_path, size=8)
    wrapped_text = wrap_text(font)
    text_bbox = draw.multiline_textbbox((0, 0), wrapped_text, font=font, align="center", spacing=4)
    return wrapped_text, font, text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1]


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


def smooth_polygon(points: list[tuple[int, int]], samples_per_edge: int = 4) -> list[tuple[int, int]]:
    """Interpolate sparse contour vertices to reduce angular fill-mask edges."""
    if len(points) < 3:
        return points

    smoothed_points = []
    point_count = len(points)
    for index in range(point_count):
        x0, y0 = points[(index - 1) % point_count]
        x1, y1 = points[index]
        x2, y2 = points[(index + 1) % point_count]
        x3, y3 = points[(index + 2) % point_count]
        for sample in range(samples_per_edge):
            t = sample / samples_per_edge
            t_squared = t * t
            t_cubed = t_squared * t
            x = 0.5 * (
                2 * x1
                + (-x0 + x2) * t
                + (2 * x0 - 5 * x1 + 4 * x2 - x3) * t_squared
                + (-x0 + 3 * x1 - 3 * x2 + x3) * t_cubed
            )
            y = 0.5 * (
                2 * y1
                + (-y0 + y2) * t
                + (2 * y0 - 5 * y1 + 4 * y2 - y3) * t_squared
                + (-y0 + 3 * y1 - 3 * y2 + y3) * t_cubed
            )
            smoothed_points.append((round(x), round(y)))
    return smoothed_points


def detect_white_balloon_region(
    image: Image.Image,
    text_box: tuple[int, int, int, int],
) -> tuple[int, int, int, int, Image.Image] | None:
    x1, y1, x2, y2 = text_box
    box_width, box_height = x2 - x1, y2 - y1
    padding = max(24, ceil(min(box_width, box_height) * 0.55))
    crop_x1, crop_y1 = max(0, x1 - padding), max(0, y1 - padding)
    crop_x2, crop_y2 = min(image.width, x2 + padding), min(image.height, y2 + padding)
    grayscale = image.crop((crop_x1, crop_y1, crop_x2, crop_y2)).convert("L")
    text_region = grayscale.crop(
        (x1 - crop_x1, y1 - crop_y1, x2 - crop_x1, y2 - crop_y1)
    )

    text_pixels = text_region.load()
    seed = None
    brightest_pixel = 224
    for y in range(text_region.height):
        for x in range(text_region.width):
            brightness = text_pixels[x, y]
            if brightness > brightest_pixel:
                brightest_pixel = brightness
                seed = (x + x1 - crop_x1, y + y1 - crop_y1)
    if seed is None:
        return None

    light_pixels = grayscale.point(lambda value: 255 if value >= 225 else 0)
    component = light_pixels.copy()
    ImageDraw.floodfill(component, seed, 128)
    component_mask = component.point(lambda value: 255 if value == 128 else 0)
    component_bounds = component_mask.getbbox()
    touches_unbounded_crop_edge = (
        component_bounds is not None
        and (
            (component_bounds[0] == 0 and crop_x1 > 0)
            or (component_bounds[1] == 0 and crop_y1 > 0)
            or (component_bounds[2] >= grayscale.width and crop_x2 < image.width)
            or (component_bounds[3] >= grayscale.height and crop_y2 < image.height)
        )
    )
    if (
        component_bounds is None
        or touches_unbounded_crop_edge
    ):
        return None

    exterior = ImageChops.invert(component_mask)
    for x in range(exterior.width):
        if exterior.getpixel((x, 0)) == 255:
            ImageDraw.floodfill(exterior, (x, 0), 128)
        if exterior.getpixel((x, exterior.height - 1)) == 255:
            ImageDraw.floodfill(exterior, (x, exterior.height - 1), 128)
    for y in range(exterior.height):
        if exterior.getpixel((0, y)) == 255:
            ImageDraw.floodfill(exterior, (0, y), 128)
        if exterior.getpixel((exterior.width - 1, y)) == 255:
            ImageDraw.floodfill(exterior, (exterior.width - 1, y), 128)

    enclosed_holes = exterior.point(lambda value: 255 if value == 255 else 0)
    balloon_mask = ImageChops.lighter(component_mask, enclosed_holes)
    mask_bounds = balloon_mask.getbbox()
    if mask_bounds is None:
        return None
    mask_width = mask_bounds[2] - mask_bounds[0]
    mask_height = mask_bounds[3] - mask_bounds[1]
    mask_area = sum(balloon_mask.histogram()[1:])
    text_box_area = box_width * box_height
    if (
        mask_width < box_width * 0.6
        or mask_height < box_height * 0.6
        or mask_area < text_box_area * 0.3
        or mask_area > text_box_area * 4
    ):
        return None

    return crop_x1, crop_y1, crop_x2, crop_y2, balloon_mask


def create_oval_label_mask(
    image_size: tuple[int, int],
    text_box: tuple[int, int, int, int],
) -> tuple[int, int, int, int, Image.Image]:
    x1, y1, x2, y2 = text_box
    box_width, box_height = x2 - x1, y2 - y1
    padding_x = max(4, round(box_width * 0.18))
    padding_y = max(4, round(box_height * 0.25))
    fill_x1 = max(0, x1 - padding_x)
    fill_y1 = max(0, y1 - padding_y)
    fill_x2 = min(image_size[0], x2 + padding_x)
    fill_y2 = min(image_size[1], y2 + padding_y)
    mask = Image.new("L", (fill_x2 - fill_x1, fill_y2 - fill_y1), 0)
    ImageDraw.Draw(mask).ellipse(
        (0, 0, mask.width - 1, mask.height - 1),
        fill=255,
    )
    return fill_x1, fill_y1, fill_x2, fill_y2, mask


def parse_json_response(raw_response: str):
    raw_json = raw_response.strip()
    if raw_json.startswith("```"):
        raw_json = raw_json.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(raw_json)


def is_valid_normalized_bbox(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 4
        and all(
            type(coordinate) in (int, float)
            and isfinite(coordinate)
            and 0 <= coordinate <= 1000
            for coordinate in value
        )
        and value[0] < value[2]
        and value[1] < value[3]
    )


def is_valid_normalized_polygon(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) >= 3
        and all(
            isinstance(point, list)
            and len(point) == 2
            and all(
                type(coordinate) in (int, float)
                and isfinite(coordinate)
                and 0 <= coordinate <= 1000
                for coordinate in point
            )
            for point in value
        )
    )


def match_balloon_geometry(
    translations: list[dict[str, object]],
    regions: list[dict[str, object]],
) -> tuple[list[dict[str, object]], int]:
    valid_regions = []
    for region in regions:
        region_kind = region.get("kind")
        if not is_valid_normalized_bbox(region.get("bbox_2d")):
            continue
        if region_kind == "technique_label":
            valid_regions.append(region)
        elif (
            (region_kind == "speech_bubble" or region_kind == "narrative_caption")
            and is_valid_normalized_polygon(region.get("bubble_polygon"))
        ):
            valid_regions.append(region)

    matches = []
    for translation_index, translation in enumerate(translations):
        translation_kind = translation.get("kind")
        text_box = translation.get("bbox_2d")
        if not is_valid_normalized_bbox(text_box):
            continue
        tx1, ty1, tx2, ty2 = text_box
        text_area = (tx2 - tx1) * (ty2 - ty1)
        for region_index, region in enumerate(valid_regions):
            region_kind = region.get("kind")
            if translation_kind == "technique_label":
                if region_kind != "technique_label":
                    continue
            elif region_kind != "speech_bubble" and region_kind != "narrative_caption":
                continue
            rx1, ry1, rx2, ry2 = region["bbox_2d"]
            intersection_width = max(0, min(tx2, rx2) - max(tx1, rx1))
            intersection_height = max(0, min(ty2, ry2) - max(ty1, ry1))
            intersection = intersection_width * intersection_height
            if not intersection:
                continue
            region_area = (rx2 - rx1) * (ry2 - ry1)
            text_coverage = intersection / text_area
            intersection_over_union = intersection / (
                text_area + region_area - intersection
            )
            if text_coverage >= 0.5 and intersection_over_union >= 0.08:
                matches.append(
                    (
                        intersection_over_union,
                        text_coverage,
                        translation_index,
                        region_index,
                    )
                )

    assigned_translations = set()
    assigned_regions = set()
    assignments = {}
    for _, _, translation_index, region_index in sorted(matches, reverse=True):
        if (
            translation_index in assigned_translations
            or region_index in assigned_regions
        ):
            continue
        assigned_translations.add(translation_index)
        assigned_regions.add(region_index)
        assignments[translation_index] = valid_regions[region_index]

    matched_translations = []
    for index, translation in enumerate(translations):
        region = assignments.get(index)
        if region is None:
            continue
        matched = dict(translation)
        matched["kind"] = region["kind"]
        matched["bbox_2d"] = list(region["bbox_2d"])
        matched["bubble_polygon"] = (
            None
            if region["kind"] == "technique_label"
            else [list(point) for point in region["bubble_polygon"]]
        )
        matched_translations.append(matched)

    return matched_translations, len(translations) - len(matched_translations)


def detect_balloon_geometry(b64_img: str) -> list[dict[str, object]]:
    if GEOMETRY_PROMPT is None:
        raise RuntimeError("Balloon geometry detection requires geometry_prompt in config.json")

    response = chat_completion_with_timeout(
        "Geometry detection",
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": GEOMETRY_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                    },
                ],
            },
        ],
        **GEOMETRY_REASONING_OPTIONS,
    )
    raw_response = response.choices[0].message.content
    if not isinstance(raw_response, str) or not raw_response.strip():
        raise ValueError("Geometry model returned an empty response")
    try:
        regions = parse_json_response(raw_response)
    except json.JSONDecodeError as error:
        raise ValueError("Geometry model returned invalid JSON") from error
    if not isinstance(regions, list) or not all(
        isinstance(region, dict) for region in regions
    ):
        raise ValueError("Geometry model response must be an array of objects")
    return regions


def proofread_translations(balloons: list[dict[str, object]]) -> None:
    if PROOFREAD_PROMPT is None:
        raise RuntimeError("Proofreading requires proofread_prompt in config.json")

    entries = []
    for index, balloon in enumerate(balloons):
        translation = balloon.get("translation")
        if not isinstance(translation, str) or not translation.strip():
            continue
        original_text = balloon.get("original_text")
        entries.append({
            "id": index,
            "original_text": original_text if isinstance(original_text, str) else "",
            "translation": translation,
        })

    if not entries:
        return

    response = chat_completion_with_timeout(
        "Proofreading",
        model=MODEL,
        temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": PROOFREAD_PROMPT},
            {
                "role": "user",
                "content": json.dumps(entries, ensure_ascii=False),
            },
        ],
        **TRANSLATION_REASONING_OPTIONS,
    )
    raw_response = response.choices[0].message.content
    if not isinstance(raw_response, str) or not raw_response.strip():
        raise ValueError("Proofreading model returned an empty response")
    try:
        reviewed = parse_json_response(raw_response)
    except json.JSONDecodeError as error:
        raise ValueError("Proofreading model returned invalid JSON") from error

    if not isinstance(reviewed, list):
        raise ValueError("Proofreading response must be a JSON array")

    expected_ids = {entry["id"] for entry in entries}
    revisions = {}
    for item in reviewed:
        if (
            not isinstance(item, dict)
            or type(item.get("id")) is not int
            or item["id"] not in expected_ids
            or not isinstance(item.get("translation"), str)
            or not item["translation"].strip()
            or item["id"] in revisions
        ):
            raise ValueError("Proofreading response contains an invalid or duplicate item")
        revisions[item["id"]] = item["translation"].strip()

    if revisions.keys() != expected_ids:
        raise ValueError("Proofreading response did not return every translation")

    for index, translation in revisions.items():
        balloons[index]["translation"] = translation


def process_image(image_path: Path, output_path: Path, proofread: bool = False):
    raw_img = Image.open(image_path).convert("RGB")
    
    # 1. Resize the page to the iPad 10 Retina resolution
    ipad_img = resize_for_ipad(raw_img)
    orig_w, orig_h = ipad_img.size

    # 2. Create a reduced square copy for Qwen3-VL
    b64_img, content_box = encode_for_vlm(ipad_img)

    geometry_regions = None
    if GEOMETRY_PROMPT is not None:
        geometry_regions = detect_balloon_geometry(b64_img)
        if not geometry_regions:
            ipad_img.save(output_path, format="JPEG", quality=92, optimize=True)
            return

    response = chat_completion_with_timeout(
        "Translation",
        model=MODEL,
        temperature=TEMPERATURE,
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
        **TRANSLATION_REASONING_OPTIONS,
    )

    raw_json = response.choices[0].message.content
    if not isinstance(raw_json, str):
        ipad_img.save(output_path, format="JPEG", quality=92, optimize=True)
        return
    try:
        balloons = parse_json_response(raw_json)
    except json.JSONDecodeError:
        # If no text is found or parsing fails, save the resized page
        ipad_img.save(output_path, format="JPEG", quality=92, optimize=True)
        return

    if not isinstance(balloons, list) or not all(isinstance(item, dict) for item in balloons):
        ipad_img.save(output_path, format="JPEG", quality=92, optimize=True)
        return
    if geometry_regions is not None and balloons:
        balloons, skipped = match_balloon_geometry(balloons, geometry_regions)
        if skipped:
            print(
                f"Geometry check: skipped {skipped} candidate region(s) "
                "without a matching balloon or caption."
            )
    for balloon in balloons:
        remap_balloon_coordinates(balloon, content_box)
    if proofread and balloons:
        print("Proofreading page translations...")
        proofread_translations(balloons)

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
        layout_x1, layout_y1, layout_x2, layout_y2 = px1, py1, px2, py2
        if b.get("kind") == "technique_label":
            fill_x1, fill_y1, fill_x2, fill_y2, fill_mask = create_oval_label_mask(
                ipad_img.size, (px1, py1, px2, py2)
            )
        else:
            segmented_region = detect_white_balloon_region(
                ipad_img, (px1, py1, px2, py2)
            )
            if segmented_region is not None:
                fill_x1, fill_y1, fill_x2, fill_y2, fill_mask = segmented_region
                if fill_mask.getbbox() is None:
                    continue
                feather_radius = max(1.0, min(box_w, box_h) * 0.01)
                fill_mask = fill_mask.filter(ImageFilter.GaussianBlur(feather_radius))
            elif bubble_polygon is not None:
                bubble_polygon = smooth_polygon(bubble_polygon)
                fill_x1, fill_y1, fill_x2, fill_y2 = px1, py1, px2, py2
                fill_mask = Image.new("L", (box_w, box_h), 0)
                mask_draw = ImageDraw.Draw(fill_mask)
                mask_draw.polygon(
                    [(x - px1, y - py1) for x, y in bubble_polygon],
                    fill=255,
                )
                if fill_mask.getbbox() is None:
                    continue
                fill_margin = max(2, round(min(box_w, box_h) * 0.05))
                fill_mask = fill_mask.filter(ImageFilter.GaussianBlur(fill_margin * 0.7))
                fill_mask = fill_mask.point(lambda value: 255 if value >= 16 else 0)
                feather_radius = max(1.0, min(box_w, box_h) * 0.015)
                feathered_mask = fill_mask.filter(ImageFilter.GaussianBlur(feather_radius))
                fill_mask = ImageChops.lighter(fill_mask, feathered_mask)
            else:
                feather_radius = max(1.0, min(box_w, box_h) * 0.015)
                padding = ceil(feather_radius * 3)
                fill_x1 = max(0, px1 - padding)
                fill_y1 = max(0, py1 - padding)
                fill_x2 = min(orig_w, px2 + padding)
                fill_y2 = min(orig_h, py2 + padding)
                fill_mask = Image.new("L", (fill_x2 - fill_x1, fill_y2 - fill_y1), 0)
                mask_draw = ImageDraw.Draw(fill_mask)
                mask_draw.rectangle(
                    (px1 - fill_x1, py1 - fill_y1, px2 - fill_x1, py2 - fill_y1),
                    fill=255,
                )
                feathered_mask = fill_mask.filter(ImageFilter.GaussianBlur(feather_radius))
                fill_mask = ImageChops.lighter(fill_mask, feathered_mask)
        if fill_mask.getbbox() is None:
            continue

        if b.get("kind") != "technique_label":
            center_x, center_y = mask_centroid(fill_mask)
            layout_x1 = round(fill_x1 + center_x - box_w / 2)
            layout_y1 = round(fill_y1 + center_y - box_h / 2)
            layout_x2 = layout_x1 + box_w
            layout_y2 = layout_y1 + box_h

        layout_w = layout_x2 - layout_x1
        layout_h = layout_y2 - layout_y1
        fit_inset_x = round(layout_w * TEXT_FIT_INSET_RATIO)
        fit_inset_y = round(layout_h * TEXT_FIT_INSET_RATIO)
        wrapped_text, font, text_w, text_h = wrap_and_fit_text(
            draw,
            translation,
            max(10, layout_w - fit_inset_x * 2),
            max(10, layout_h - fit_inset_y * 2),
            FONT_PATH,
        )
        text_x = layout_x1 - fill_x1 + (layout_w - text_w) // 2
        text_y = layout_y1 - fill_y1 + (layout_h - text_h) // 2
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

def translate_cbz(cbz_path: str, output_directory: Path, proofread: bool = False):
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
                print(f"[{idx}/{len(images)}] Translating {img_path.name}...")
                out_file = output_directory / f"{idx:04d}.jpg"
                started_at = time.perf_counter()
                try:
                    process_image(img_path, out_file, proofread=proofread)
                except Exception:
                    elapsed = time.perf_counter() - started_at
                    page_times.append(elapsed)
                    print(f"[{idx}/{len(images)}] Page time: {elapsed:.2f} s (failed)")
                    raise
                elapsed = time.perf_counter() - started_at
                page_times.append(elapsed)
                print(f"[{idx}/{len(images)}] Page time: {elapsed:.2f} s")

    finally:
        if page_times:
            total_time = sum(page_times)
            average_time = total_time / len(page_times)
            print(
                f"Summary: {len(page_times)} pages attempted | "
                f"average: {average_time:.2f} s/page | "
                f"total: {total_time:.2f} s"
            )
        else:
            print("Summary: no pages translated.")

def get_output_path(input_path: Path, output_path: Path | None = None) -> Path:
    if output_path is not None:
        return output_path
    return input_path.with_name(f"{input_path.stem} [{TARGET_LANGUAGE}]{input_path.suffix}")


def translate_to_output(
    input_path: Path,
    output_path: Path,
    keep_temp: bool = False,
    proofread: bool = False,
) -> None:
    temporary_pages = Path(tempfile.mkdtemp(
        dir=output_path.parent,
        prefix=f".{output_path.stem}.pages.",
    ))
    print(f"Temporary page directory: {temporary_pages}")

    try:
        translate_cbz(str(input_path), temporary_pages, proofread=proofread)

        with tempfile.NamedTemporaryFile(
            dir=output_path.parent,
            prefix=f".{output_path.stem}.",
            suffix=f".tmp{output_path.suffix}",
            delete=False,
        ) as temp_file:
            temporary_archive = Path(temp_file.name)

        try:
            print("Creating CBZ archive...")
            with zipfile.ZipFile(temporary_archive, "w", zipfile.ZIP_DEFLATED) as zf_out:
                for out_img in sorted(temporary_pages.glob("*.jpg")):
                    zf_out.write(out_img, arcname=out_img.name)
            os.replace(temporary_archive, output_path)
        finally:
            temporary_archive.unlink(missing_ok=True)
    finally:
        if keep_temp:
            print(f"Keeping temporary directory: {temporary_pages}")
        else:
            shutil.rmtree(temporary_pages)


def main() -> int:
    parser = argparse.ArgumentParser(description="Translate the pages of a CBZ archive.")
    parser.add_argument("input", type=Path, help="CBZ archive to translate")
    parser.add_argument("output", type=Path, nargs="?", help="Destination CBZ archive")
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="replace the input file only after successful generation",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="keep the temporary page directory for inspection, including after a failure",
    )
    parser.add_argument(
        "--proofread",
        action="store_true",
        help="run an additional proofreading pass on each page",
    )
    args = parser.parse_args()

    if args.proofread and PROOFREAD_PROMPT is None:
        parser.error("--proofread requires proofread_prompt in config.json")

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
        translate_to_output(
            args.input,
            output_path,
            keep_temp=args.keep_temp,
            proofread=args.proofread,
        )
    except Exception as error:
        parser.exit(1, f"Translation failed: {error}\n")

    print(f"Done! Saved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
