# CBZ Translator

CBZ Translator translates comic-book pages in a `.cbz` archive with a vision-language model exposed through an OpenAI-compatible API. It detects speech bubbles and captions, covers the original text, and draws the translations into the page images.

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
- `temperature`: sampling temperature from `0` to `2`, applied to translation and proofreading; defaults to `0.1` if omitted.
- `translation_reasoning_effort`: reasoning effort for the page-reading/translation request and the optional proofreading request; use `none` to disable, `low` to limit, or `default` to defer to the model template.
- `geometry_reasoning_effort`: reasoning effort for the geometry-only request; use the same supported values as above.
- `request_timeout_seconds`: initial timeout per model request, in seconds; defaults to `300`.
- `request_timeout_increment_seconds`: number of seconds added to the timeout after each timed-out attempt; defaults to `300`.
- `max_timeout_retries`: number of retries after the initial timeout; defaults to `3`. After the final timeout, the affected page fails and the process exits with an error.
- `target_language`: the desired output language, for example `Italian` or `French`.
- `reading_direction`: the comic reading order, either `left-to-right` or `right-to-left`.
- `system_prompt`: the English translator instructions. `{target_language}` and `{reading_direction}` are replaced with their configured values.
- `prompt`: the English prompt template. The program replaces `{target_language}` with the configured language.
- `geometry_prompt`: optional geometry-only instructions for a second model pass. Keep this in the local `config.json`; it is intentionally omitted from the shareable template.
- `proofread_prompt`: optional proofreading instructions used by `--proofread`.

The llama.cpp server must support the `reasoning_effort` chat-completion option for these settings to take effect; the model's chat template also needs to honor the selected effort. Each setting defaults to the model template when omitted.

All model requests use the configured timeout sequence. With the defaults, each request is allowed 5, 10, 15, and then 20 minutes; only timeouts are retried, and other API errors are surfaced immediately.

Keep translation and geometry guidance in the local `config.json`; the Python script uses those prompts without appending translation instructions. The page is letterboxed onto the square model canvas without stretching, and returned coordinates are mapped back to the page. Ask the translation prompt to return `original_text` alongside each translation, so unchanged text can be left untouched. When `geometry_prompt` is configured, a separate pass identifies complete balloon/caption boundaries and tightly bounded technique or attack labels, while excluding SFX and decorative lettering. Geometry runs first; pages with no detected regions are saved without a translation request. Pages with detected regions use both passes, adding one request compared with the legacy single-pass mode. A translation is overlaid only when its text box matches a valid geometry region; unmatched text is left untouched. Pillow segments bright balloon interiors enclosed by dark outlines, including balloons closed by the page edge. This mask follows the actual contour and centers text on its visible area; narrow containers receive a smaller font to respect curved borders. Technique labels are covered with a compact white oval instead of a balloon mask. If a balloon boundary cannot be safely segmented, the geometry polygon is used; there is no rectangular mask fallback in this mode. Without `geometry_prompt`, the legacy single-pass geometry and segmentation behavior remains enabled. Italian text is wrapped using syllabic hyphenation when a word cannot fit on a line. The shareable `config.example.json` remains a generic template.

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

Keep the translated page directory after the run for inspection:

```bash
python translate_cbz.py comic.cbz --keep-temp
```

Run an additional proofreading pass on each page:

```bash
python translate_cbz.py comic.cbz --proofread
```

The optional pass uses `proofread_prompt` from the local `config.json` and makes one extra model request per page with detected text. It is disabled by default; page timing includes proofreading when enabled.

Input and output paths must differ unless `--in-place` is used. Translated pages are written one by one to a temporary directory beside the destination; its path is printed so you can inspect the pages while translation runs. After all pages are translated, they are compressed into a temporary archive and renamed to the final path. The temporary directory and archive are removed afterward unless `--keep-temp` is specified; with that option the directory is retained even if translation fails. If generation fails, an existing destination is left unchanged.

For all command-line options, run:

```bash
python translate_cbz.py --help
```
