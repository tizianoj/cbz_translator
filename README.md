# CBZ Translator

CBZ Translator translates comic-book pages in a `.cbz` archive with a vision-language model exposed through an OpenAI-compatible API. It detects speech bubbles and captions, requests translated text, normalized bounding boxes, and balloon outlines from the model, covers the original text, and draws the translations into the page images.

The program processes `.jpg`, `.jpeg`, `.png`, and `.webp` files in sorted path order. It resizes pages for the iPad 10 format: portrait pages use a width of 1640 pixels and landscape pages use 2360 pixels. Model input is resized to 1024 x 1024 pixels. Output pages are saved as JPEGs in a new CBZ archive, using the bundled comic font at `fonts/animace2_reg.otf`.

## Requirements

- Python 3.10 or newer
- An OpenAI-compatible vision API endpoint and a vision-language model

Create a virtual environment and install the project dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

## Configuration

Create a local configuration from the committed template:

```bash
cp config.example.json config.json
```

Edit `config.json` and set these values:

- `engine_url`: the API base URL, including the endpoint prefix such as `/v1`.
- `api_key`: the key expected by the API server.
- `model`: the vision-language model identifier.
- `target_language`: the desired output language, for example `Italian` or `French`.
- `reading_direction`: the comic reading order, either `left-to-right` or `right-to-left`.
- `system_prompt`: the English translator instructions. `{target_language}` and `{reading_direction}` are replaced with their configured values.
- `prompt`: the English prompt template. The program replaces `{target_language}` with the configured language.

Keep translation guidance and the response schema in the local `config.json` prompts; the Python script uses those prompts without appending translation instructions. Ask the model to return `original_text` alongside each bounding box and translation, so unchanged text can be left untouched, and a normalized `bubble_polygon` tracing just inside each balloon or caption border. Python expands and softens the polygon for the white fill to help cover original lettering; translated text is laid out in the bounding box rather than clipped to the polygon. If the polygon is missing or invalid, the script uses a softly feathered bounding-box fill. The shareable `config.example.json` remains a generic template.

The local `config.json` is ignored by Git; `config.example.json` is the shareable template.

## Usage

Translate an archive and automatically add the target language to the output filename:

```bash
python translate_cbz.py comic.cbz
```

With `target_language` set to `Italian`, this creates `comic [Italian].cbz` beside the input file.

Specify a different output path:

```bash
python translate_cbz.py comic.cbz translated.cbz
```

Replace the input archive in place after successful generation:

```bash
python translate_cbz.py comic.cbz --in-place
```

Input and output paths must differ unless `--in-place` is used. Translated pages are written one by one to a temporary directory beside the destination; its path is printed so you can inspect the pages while translation runs. After all pages are translated, they are compressed into a temporary archive and renamed to the final path. The temporary directory and archive are removed afterward. If generation fails, an existing destination is left unchanged.

For all command-line options, run:

```bash
python translate_cbz.py --help
```
