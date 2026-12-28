import base64
import io
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont

CONFIG_PATH = Path(__file__).parent / "config.json"
with CONFIG_PATH.open(encoding="utf-8") as config_file:
    CONFIG = json.load(config_file)

client = OpenAI(base_url=CONFIG["engine_url"], api_key=CONFIG["api_key"])
MODEL = CONFIG["model"]
PROMPT = CONFIG["prompt"]

IPAD_10_PORTRAIT_WIDTH = 1640   # Pagina singola (verticale)
IPAD_10_LANDSCAPE_WIDTH = 2360  # Doppia pagina (orizzontale)
VLM_INPUT_SIZE = 1024           # Risoluzione quadrata per Qwen3-VL
#FONT_PATH = "arial.ttf"         # Sostituisci con un font fumetti (es. WildWords.ttf / Komika.ttf)
FONT_PATH = str(Path(__file__).parent / "fonts" / "animace2_reg.otf") # Font fumetti incluso nel progetto


def resize_for_ipad(img: Image.Image) -> Image.Image:
    w, h = img.size
    # Se la pagina è orizzontale (doppia pagina), usa la larghezza landscape dell'iPad
    target_width = IPAD_10_LANDSCAPE_WIDTH if w >= h else IPAD_10_PORTRAIT_WIDTH
    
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
    """Trova la dimensione massima del font che fa stare il testo nel box."""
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

    # Fallback al font minimo
    font = ImageFont.truetype(font_path, size=12)
    return text, font, max_w, max_h

def process_image(image_path: Path, output_path: Path):
    raw_img = Image.open(image_path).convert("RGB")
    
    # 1. Porta subito la pagina alla risoluzione Retina dell'iPad 10
    ipad_img = resize_for_ipad(raw_img)
    orig_w, orig_h = ipad_img.size

    # 2. Crea copia quadrata ridotta per Qwen3-VL
    b64_img = encode_for_vlm(ipad_img)

    response = client.chat.completions.create(
        model=MODEL,
        temperature=0.1,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
            ],
        }],
    )

    raw_json = response.choices[0].message.content.strip()
    if raw_json.startswith("```"):
        raw_json = raw_json.split("\n", 1).rsplit("```", 1)[0]

    try:
        balloons = json.loads(raw_json)
    except json.JSONDecodeError:
        # Se il modello non trova testo o fallisce il parsing, salva la pagina ridimensionata
        ipad_img.save(output_path, format="JPEG", quality=92, optimize=True)
        return

    draw = ImageDraw.Draw(ipad_img)

    for b in balloons:
        if "bbox_2d" not in b or not b.get("it"):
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

        # Cancella il testo originale
        draw.rectangle([px1, py1, px2, py2], fill="white")

        # Adatta e centra il testo tradotto nel box
        wrapped_text, font, text_w, text_h = wrap_and_fit_text(draw, b["it"], box_w, box_h, FONT_PATH)
        text_x = px1 + (box_w - text_w) // 2
        text_y = py1 + (box_h - text_h) // 2
        draw.multiline_text((text_x, text_y), wrapped_text, fill="black", font=font, align="center", spacing=4)

    ipad_img.save(output_path, format="JPEG", quality=92, optimize=True)

def translate_cbz(cbz_path: str, output_cbz_path: str):
    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
    with tempfile.TemporaryDirectory() as tmp_in, tempfile.TemporaryDirectory() as tmp_out:
        with zipfile.ZipFile(cbz_path, "r") as zf:
            zf.extractall(tmp_in)

        images = sorted([
            p for p in Path(tmp_in).rglob("*")
            if p.suffix.lower() in valid_exts and not p.name.startswith(".")
        ])

        for idx, img_path in enumerate(images, 1):
            print(f"[{idx}/{len(images)}] Traduzione {img_path.name}...")
            out_file = Path(tmp_out) / f"{idx:04d}.jpg"
            process_image(img_path, out_file)

        with zipfile.ZipFile(output_cbz_path, "w", zipfile.ZIP_DEFLATED) as zf_out:
            for out_img in sorted(Path(tmp_out).glob("*.jpg")):
                zf_out.write(out_img, arcname=out_img.name)

    print(f"Fatto! Salvato in: {output_cbz_path}")

# Esempio:
# translate_cbz("Volume_01.cbz", "Volume_01_ITA_iPad.cbz")
