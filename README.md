# ProductShot

Turns raw product photos into clean, on-brand images ready for a website:
removes the background, detects the product, sizes/centers it consistently,
and adds two logos onto a square canvas — saved as `.webp`.

Works on a single image or a whole folder at once.

## Requirements

Listed in `requirements.txt`:

- **Pillow** — image loading, resizing, compositing
- **numpy** — pixel-level array operations (edge cleanup, masking)
- **scipy** — connected-component detection (used to discard stray disconnected leftovers like watermark stickers)
- **rembg** + **onnxruntime** — AI background removal (optional at runtime — the script falls back to a simpler method if these aren't installed, see below)

Install all of them with:
```bash
pip install -r requirements.txt --break-system-packages
```

## Setup

```bash
pip install -r requirements.txt --break-system-packages
```

Background removal uses AI models via the
[`rembg`](https://github.com/danielgatis/rembg) library. Two models are
supported (`--bg-model`):

- **[U²-Net](https://github.com/xuebinqin/U-2-Net)** (`u2net.onnx`, ~176MB) — the default, faster
- **isnet-general-use** (`isnet-general-use.onnx`, ~179MB) — sometimes catches thin/reflective details (e.g. a shiny chrome leg nearly matching a white background) that u2net misses entirely

Neither model is universally better — if a specific part of the product
keeps vanishing from your output with one model, try the other for that
photo. Both download automatically on first use, from:

```
https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx
https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx
```

If you'd rather grab them yourself first (faster on a slow connection, or to
set up the repo layout below), download directly:

```bash
mkdir -p models
wget -c "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx" -O models/u2net.onnx
wget -c "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx" -O models/isnet-general-use.onnx
```

(`-c` resumes the download if it gets interrupted — useful on a slow
connection. You only need to download the ones you actually plan to use —
skip `isnet-general-use.onnx` if you're happy with the default.)

Put them in a `models/` folder next to `productshot.py` (recommended layout
below) and they'll be found automatically, no re-download, no extra flags.

```
your-project/
├── productshot.py
├── requirements.txt
├── models/
│   ├── u2net.onnx
│   └── isnet-general-use.onnx
├── input/
└── output/
```

**Don't commit these files to the repo** — ~176-179MB each is too large for
git and will bloat every clone. Add `models/` to `.gitignore` (already
included if you're using the `.gitignore` from this repo) and instead let
each person either run the download commands above once, or let the script
auto-download whichever model is needed on first use.

If you don't have `rembg` installed at all, the script automatically falls
back to a simpler corner-based background remover (`--bg-removal flood`) —
works well for plain/white studio photos, no model or install needed.

## Quick start

**One product:**
```bash
python3 productshot.py --product photo.jpg --output result.webp
```

**A whole folder:**
```bash
python3 productshot.py --input-dir input --output-dir output
```

Every image found in `input/` gets processed and saved as `<name>.webp` in
`output/`.

## Adding logos

```bash
python3 productshot.py \
  --input-dir input --output-dir output \
  --canvas-size 1030 \
  --logo1 logos/logo1.png \
  --logo2 logos/logo2.png
```

- **Logo 1** goes top-left.
- **Logo 2** goes bottom-center.
- The product automatically fills whatever space is left over between them
  (auto-position, on by default) — centered, with margins, never
  overlapping either logo.

Only the logo file paths are required — size and position for both logos,
and the product's size and position, are all auto-computed from
`--canvas-size`. Everything below is optional and only needed if you want to
override a specific default.

## Common options

| Flag | What it does | Default |
|---|---|---|
| `--canvas-size` | Final square image size in px | `1030` |
| `--quality` | WebP quality (0-100); `100` auto-switches to lossless | `75` |
| `--lossless` | Force exact-pixel WebP output (bigger files) | off |
| `--background` | Canvas background color, or `none` for transparent | `white` |
| `--fill-ratio` | How much of the available space (after logos) the product fills | `0.65` |
| `--logo1-size` / `--logo2-size` | Logo width in px | ~22% / ~40% of canvas |
| `--logo1-top` / `--logo1-left` | Logo 1 offset from top-left | ~2% of canvas |
| `--logo2-bottom` | Logo 2 offset from bottom | ~3% of canvas |
| `--product-size` | Force an exact product size instead of auto-fit | auto |
| `--product-top` | Force an exact product top position instead of auto-fit | auto |
| `--bg-removal` | `auto`, `rembg`, or `flood` | `auto` |
| `--bg-model` | Which rembg AI model: `u2net` or `isnet-general-use` | `u2net` |
| `--edge-erode` | Shrink cut-out edges inward (px) to kill background fringe | `1` |
| `--clear-region` | Force-blank a region (`x1,y1,x2,y2` as 0.0-1.0 fractions) — for template graphics like size labels or watermarks that background removal mistakes for the product. Repeatable. | none |
| `--debug` | Save a cropped preview of what was detected as "the product" per image, for troubleshooting | off |
| `--u2net-dir` | Folder containing already-downloaded model file(s) — despite the name, this covers both `u2net.onnx` and `isnet-general-use.onnx` (it's rembg's shared model directory) | auto-detected |

Run `python3 productshot.py --help` for the complete list.

## Changing any option

Every default in the table above can be overridden by adding its flag to
your command — you don't need to touch the code. Example, starting from the
basic batch command and overriding several defaults at once:

```bash
python3 productshot.py \
  --input-dir input --output-dir output \
  --canvas-size 720 \
  --logo1 logos/logo1.png --logo1-size 200 --logo1-top 15 --logo1-left 15 \
  --logo2 logos/logo2.png --logo2-size 300 --logo2-bottom 25 \
  --fill-ratio 0.7 \
  --quality 90 \
  --background white
```

What each override does here:
- `--canvas-size 720` — smaller output than the default 1030px
- `--logo1-size 200` / `--logo1-top 15` / `--logo1-left 15` — exact logo 1 width and position, instead of the auto-computed ~22%/2%/2%
- `--logo2-size 300` / `--logo2-bottom 25` — exact logo 2 width and bottom offset, instead of the auto-computed ~40%/3%
- `--fill-ratio 0.7` — product fills 70% of the leftover space instead of the default 65%
- `--quality 90` — sharper/larger files than the default 75
- `--background white` — this is already the default, shown here just to illustrate the pattern (change to a hex code like `#f5f5f5` for an off-white, or `none` for transparent)

You only need to include the flags you actually want to change — anything
you omit just uses its normal default from the table above.

## Troubleshooting

**Background isn't being removed / whole photo is treated as the product**
`rembg` probably isn't installed for the Python interpreter you're running.
Check with:
```bash
python3 -c "import rembg; print('rembg OK')"
```
If that fails, install it with the *same* `python3`:
```bash
python3 -m pip install rembg onnxruntime --break-system-packages
```
Or just use `--bg-removal flood` to skip rembg entirely.

**A watermark, size label, or logo sticker survives in the output**
By default, only the single largest connected shape in the cutout is kept
(`--keep-largest-only`, on by default) — this alone removes most stray
disconnected leftovers automatically, no configuration needed. If a graphic
is directly touching/overlapping the product's shadow, the segmentation
model can mistake it for part of the product, and there's no fully-automatic
fix for that (OCR and color-based heuristics were tried and are not
reliable enough for stylized/textured template graphics). If your catalog
reuses one consistent template, use `--debug` on a couple of sample photos
to find the graphic's position, then blank it with
`--clear-region x1,y1,x2,y2` (fractions of the image) — the same region
tends to work across the whole batch since the overlay position is usually
fixed by the template, not the product. This is a per-template workaround,
not a general one; a batch mixing several different templates would need
different regions per template.

**A part of the product (e.g. a thin/reflective leg) is missing entirely**
This isn't cropping or erosion cutting it off — the AI model sometimes never
detects it as foreground at all, usually when a bright/reflective part (like
chrome) is very close in brightness to a white background. Check with
`--debug`: if the missing part is absent even in the raw debug crop, try the
other model:
```bash
--bg-model isnet-general-use
```
It catches details the default `u2net` model sometimes completely misses
(and vice versa — neither is strictly better, see Setup above).

**There's a dark/gray border around the cut-out product**
This is leftover background color bleeding through semi-transparent edge
pixels. The script corrects for it automatically, but if it's still visible,
try `--edge-erode 2`.

**Output looks soft/blurry**
Check with `--debug` — if the cropped object in the debug preview is small
and the canvas/product-size is much larger, the source photo doesn't have
enough resolution and is being stretched. Use a higher-resolution source
photo; no setting fixes this after the fact.

**Product looks too big or too small**
Adjust `--fill-ratio` (lower = smaller product, more margin). Logo sizes are
separately controlled by `--logo1-size` / `--logo2-size`.