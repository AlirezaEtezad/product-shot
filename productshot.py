#!/usr/bin/env python3
"""
ProductShot

Turns raw product photos into clean, on-brand images ready for a website:
removes the background, detects the product and normalizes its size,
centers it, and adds two logos -- all sized/positioned automatically from
just --canvas-size, with every value overridable. Saves as .webp.

Usage example:

    python productshot.py \
        --input-dir input --output-dir output \
        --canvas-size 1030 \
        --logo1 logos/logo1.png \
        --logo2 logos/logo2.png

Run "python productshot.py --help" for the full list of options.
"""

import argparse
import os
import sys
from pathlib import Path

from PIL import Image, ImageFilter
import numpy as np
from scipy import ndimage

# --- Auto-locate an already-downloaded u2net.onnx so rembg doesn't try to
# re-download it. Checks (in order): a --u2net-dir the user passes later,
# the U2NET_HOME env var if already set, then a "models/" subfolder and the
# folder itself, for both the script's own location and the current working
# directory. rembg reads U2NET_HOME lazily (only when it actually needs the
# model), so it's fine to set this before parsing args.
if not os.environ.get("U2NET_HOME"):
    _script_dir = Path(__file__).resolve().parent
    _search_dirs = (
        _script_dir / "models",
        _script_dir,
        Path.cwd() / "models",
        Path.cwd(),
    )
    for _candidate_dir in _search_dirs:
        if (_candidate_dir / "u2net.onnx").is_file():
            os.environ["U2NET_HOME"] = str(_candidate_dir)
            break

try:
    from rembg import remove as rembg_remove, new_session as rembg_new_session
    REMBG_AVAILABLE = True
except Exception:
    REMBG_AVAILABLE = False


def load_rgba(path: str) -> Image.Image:
    img = Image.open(path)
    return img.convert("RGBA")


def has_transparency(img: Image.Image) -> bool:
    """Quick check: does the image already have an alpha channel with
    actual transparent pixels (i.e. background already removed)?"""
    if img.mode != "RGBA":
        return False
    alpha = img.getchannel("A")
    extrema = alpha.getextrema()
    # If min alpha is 255, there is no transparency at all.
    return extrema[0] < 250


def remove_background_flood_fill(img: Image.Image, tolerance: int = 20) -> Image.Image:
    """Fallback background remover, no ML model needed. Works well for
    typical product photos shot on a plain/white background: flood-fills
    from the 4 corners, treating any pixel close in color to the corners
    as background and making it transparent. Not as good as rembg on
    busy/gradient backgrounds, but solid for plain studio shots."""
    rgba = img.convert("RGBA")
    arr = np.array(rgba).astype(np.int16)
    h, w = arr.shape[:2]
    rgb = arr[:, :, :3]

    # Sample corner colors (small patches, average, to avoid single-pixel noise)
    patch = 10
    corners = [
        rgb[0:patch, 0:patch].reshape(-1, 3),
        rgb[0:patch, w - patch:w].reshape(-1, 3),
        rgb[h - patch:h, 0:patch].reshape(-1, 3),
        rgb[h - patch:h, w - patch:w].reshape(-1, 3),
    ]
    corner_colors = [c.mean(axis=0) for c in corners]

    mask_bg = np.zeros((h, w), dtype=bool)
    for color in corner_colors:
        diff = np.abs(rgb - color).sum(axis=2)
        mask_bg |= diff < tolerance * 3  # tolerance per channel, summed over 3 channels

    alpha = np.where(mask_bg, 0, 255).astype(np.uint8)
    arr[:, :, 3] = alpha
    result = Image.fromarray(arr.astype(np.uint8), "RGBA")

    # Smooth the mask edge slightly to avoid jagged/hard edges
    a = result.getchannel("A").filter(ImageFilter.MedianFilter(3))
    result.putalpha(a)
    return result


def unpremultiply_alpha(img: Image.Image) -> Image.Image:
    """Undo premultiplied alpha. rembg returns RGB values that are already
    scaled by alpha (RGB = true_color * alpha) instead of the true color at
    full brightness -- confirmed by comparing rembg's output against the
    original photo at the same semi-transparent pixels (e.g. original
    (223,225,229) at alpha~111/255 comes back from rembg as (97,98,100),
    i.e. ~223*111/255).

    PIL's alpha_composite (used everywhere in this script to layer the
    product onto a background) assumes STRAIGHT alpha, where RGB is the
    true color regardless of alpha. Feeding it premultiplied data makes it
    apply the alpha scaling a second time, which darkens every
    semi-transparent edge -- the dark/gray halo seen around soft edges and
    partially-transparent regions. This must run immediately after rembg,
    before any other processing, to fix it at the source.
    """
    arr = np.array(img).astype(np.float32)
    alpha = arr[:, :, 3:4] / 255.0
    rgb = arr[:, :, :3]

    safe_alpha = np.clip(alpha, 1e-3, 1.0)
    true_rgb = rgb / safe_alpha
    true_rgb = np.clip(true_rgb, 0, 255)

    # Where alpha is ~0, the color is meaningless/unrecoverable -- use
    # neutral white instead of whatever the division produced.
    fully_transparent = alpha[:, :, 0] < 0.01
    true_rgb[fully_transparent] = 255

    arr[:, :, :3] = true_rgb
    return Image.fromarray(arr.astype(np.uint8), "RGBA")


_rembg_sessions = {}  # cache: model name -> session, so we don't reload per-image in a batch


def get_rembg_session(model_name: str):
    if model_name not in _rembg_sessions:
        _rembg_sessions[model_name] = rembg_new_session(model_name)
    return _rembg_sessions[model_name]


def remove_background(img: Image.Image, method: str = "auto", model: str = "u2net") -> Image.Image:
    """Remove background. method: 'auto' (rembg if available, else flood-fill
    fallback), 'rembg' (force, errors if unavailable), or 'flood' (force
    the corner flood-fill fallback).

    model: which rembg model to use ('u2net' default, or 'isnet-general-use').
    Different photos suit different models -- u2net tends to do better on
    graphic overlays sitting close to the product, isnet-general-use can
    pick up thin/reflective details (like a chrome leg nearly matching a
    white background) that u2net completely misses. There's no universally
    better choice; if a specific detail keeps vanishing, try the other one
    for that photo."""
    if method == "flood":
        return remove_background_flood_fill(img)

    if method == "rembg" or method == "auto":
        if REMBG_AVAILABLE:
            session = get_rembg_session(model)
            result = rembg_remove(img, session=session).convert("RGBA")
            return unpremultiply_alpha(result)
        elif method == "rembg":
            sys.exit(
                "Error: rembg is not installed in this Python environment.\n"
                "Install it with:\n"
                "    pip install rembg onnxruntime --break-system-packages\n"
                "(make sure you run that with the SAME python3 you use to run this script)."
            )
        else:
            print(
                "Note: rembg not installed, falling back to a simple corner-based "
                "background remover. Works fine for plain/white studio backgrounds. "
                "For better results on busier backgrounds, install rembg:\n"
                "    pip install rembg onnxruntime --break-system-packages",
                file=sys.stderr,
            )
            return remove_background_flood_fill(img)


def sample_bg_color(img: Image.Image, patch: int = 10):
    """Sample the approximate background color from the image corners
    (used to correctly un-blend edge pixels during defringing)."""
    arr = np.array(img.convert("RGB"))
    h, w = arr.shape[:2]
    corners = [
        arr[0:patch, 0:patch].reshape(-1, 3),
        arr[0:patch, w - patch:w].reshape(-1, 3),
        arr[h - patch:h, 0:patch].reshape(-1, 3),
        arr[h - patch:h, w - patch:w].reshape(-1, 3),
    ]
    all_px = np.concatenate(corners, axis=0)
    return tuple(all_px.mean(axis=0).astype(int))


def harden_alpha(img: Image.Image, threshold: int = 128) -> Image.Image:
    """Binarize the alpha mask: anything below the threshold becomes fully
    transparent, anything at/above becomes fully opaque. No in-between.

    Semi-transparent pixels (soft shadows, faint reflections, fuzzy edges
    background removal wasn't confident about) are what let a gray/smokey
    tint bleed into an otherwise white background when composited -- a
    50%-alpha gray pixel blended onto white still shows as light gray, not
    white. Hardening the mask means the background around anything that
    survives detection stays pure white, even if that survivor (e.g. text
    background removal couldn't distinguish from the product) is still
    there -- no more halo."""
    alpha = img.getchannel("A")
    hardened = alpha.point(lambda a: 255 if a >= threshold else 0)
    img = img.copy()
    img.putalpha(hardened)
    return img


def erode_alpha(img: Image.Image, px: int = 1) -> Image.Image:
    """Shrink the opaque mask inward by a pixel or two. This throws away
    the outermost edge pixels entirely (the ones most likely to still carry
    a bit of the old background color) rather than trying to mathematically
    correct them — simpler and more reliable than color un-blending alone."""
    if px <= 0:
        return img
    alpha = img.getchannel("A")
    for _ in range(px):
        alpha = alpha.filter(ImageFilter.MinFilter(3))
    img = img.copy()
    img.putalpha(alpha)
    return img


def defringe_edges(img: Image.Image, bg_color=(255, 255, 255)) -> Image.Image:
    """Remove the dark/gray fringe that often appears around cut-out edges.

    Semi-transparent boundary pixels left over from background removal
    usually still carry a blend of object color + the ORIGINAL background
    color in their RGB. When later composited onto a *different* background
    (e.g. white), that leftover color shows through as a thin dark/gray
    halo. This un-blends those edge pixels using the true original
    background color (sampled from the source photo) as the reference —
    using the wrong reference color (e.g. assuming white when the photo's
    background was actually gray/beige) makes the fringe worse, not better.
    """
    arr = np.array(img).astype(np.float32)
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3:4] / 255.0

    bg = np.array(bg_color, dtype=np.float32)

    # Only touch partially-transparent edge pixels; fully opaque/transparent
    # pixels are left untouched.
    edge_mask = (alpha[:, :, 0] > 0.02) & (alpha[:, :, 0] < 0.98)

    with np.errstate(divide="ignore", invalid="ignore"):
        unblended = (rgb - bg * (1 - alpha)) / np.clip(alpha, 1e-3, 1)
    unblended = np.clip(unblended, 0, 255)

    rgb[edge_mask] = unblended[edge_mask]
    arr[:, :, :3] = rgb
    return Image.fromarray(arr.astype(np.uint8), "RGBA")


def keep_largest_object(img: Image.Image, alpha_threshold: int = 20,
                         min_area_ratio: float = 0.01) -> Image.Image:
    """Discard everything in the alpha mask except the single largest
    connected shape. This cleans up stray leftovers that background removal
    often leaves behind -- watermark text, size labels, small logos/stickers
    near the product -- which show up as small disconnected blobs separate
    from the actual product.

    min_area_ratio: a component smaller than this fraction of the image
    area is never considered "the object" even if nothing else survives,
    to avoid keeping a stray speck when detection went wrong.
    """
    alpha = np.array(img.getchannel("A"))
    mask = alpha > alpha_threshold

    labeled, num_features = ndimage.label(mask)
    if num_features <= 1:
        return img  # nothing to clean up (0 or 1 shape already)

    sizes = ndimage.sum(mask, labeled, range(1, num_features + 1))
    largest_label = int(np.argmax(sizes)) + 1
    largest_size = sizes[largest_label - 1]

    total_area = alpha.shape[0] * alpha.shape[1]
    if largest_size < total_area * min_area_ratio:
        return img  # largest blob is tiny/noise -- safer to leave mask untouched

    cleaned_mask = labeled == largest_label

    arr = np.array(img)
    arr[:, :, 3] = np.where(cleaned_mask, arr[:, :, 3], 0)
    return Image.fromarray(arr, "RGBA")


def get_bbox(img: Image.Image, alpha_threshold: int = 20) -> tuple:
    """Get the bounding box of non-transparent pixels.

    Uses a threshold instead of raw getbbox() so faint semi-transparent
    halos/noise left by background removal (common around soft edges,
    shadows, glass, etc.) don't inflate the detected object size.
    """
    alpha = img.getchannel("A")
    # Binarize: anything above the threshold counts as "object".
    mask = alpha.point(lambda a: 255 if a > alpha_threshold else 0)
    bbox = mask.getbbox()
    if bbox is None:
        # Fully transparent image, fall back to full image
        return (0, 0, img.width, img.height)
    return bbox



def clear_regions(img: Image.Image, regions) -> Image.Image:
    """Force-clear one or more rectangular regions, given as fractions of
    the image (x1, y1, x2, y2), each 0.0-1.0. Used to blank out known
    template graphics -- logos, size labels, watermarks -- that background
    removal mistakes for part of the product, before the largest-object
    detection runs.

    Sets BOTH alpha to 0 (transparent) AND the RGB to white. Alpha alone is
    normally enough, but leftover dark colors can still be sitting under
    that transparency from the original photo -- if anything downstream
    doesn't handle the alpha channel perfectly, that leftover color can
    show through as a dark patch instead of blank/white. Setting RGB to
    white too makes it safe either way.
    """
    if not regions:
        return img
    arr = np.array(img)
    h, w = arr.shape[:2]
    for (fx1, fy1, fx2, fy2) in regions:
        x1, y1, x2, y2 = round(fx1 * w), round(fy1 * h), round(fx2 * w), round(fy2 * h)
        arr[y1:y2, x1:x2, 0:3] = 255  # white
        arr[y1:y2, x1:x2, 3] = 0      # transparent
    return Image.fromarray(arr, "RGBA")


def crop_to_content(img: Image.Image) -> Image.Image:
    """Crop image to its non-transparent bounding box."""
    bbox = get_bbox(img)
    return img.crop(bbox)


def compute_auto_layout(product_w: int, product_h: int, canvas_size: int,
                         logo1_bottom_edge: int, logo2_top_edge: int,
                         side_margin_frac: float = 0.08, gap: int = 30,
                         fill_ratio: float = 1.0):
    """Work out the best size + vertical position for the product given the
    space left over after the two logos, the way you'd place it by hand for
    a clean product listing image: centered, with breathing room on all sides,
    never overlapping either logo.

    fill_ratio: how much of the available space to actually use (1.0 = fill
    it completely, 0.7 = use 70% of it, leaving more empty margin around
    the product for a lighter, less cramped look).

    logo1_bottom_edge: y-coordinate where logo 1 ends (0 if no logo1).
    logo2_top_edge: y-coordinate where logo 2 begins (canvas_size if no logo2).
    Returns (new_w, new_h, top_y).
    """
    top_margin = max(logo1_bottom_edge + gap, round(canvas_size * 0.04))
    bottom_margin = max(canvas_size - logo2_top_edge + gap, round(canvas_size * 0.04))
    side_margin = round(canvas_size * side_margin_frac)

    available_h = max(1, canvas_size - top_margin - bottom_margin)
    available_w = max(1, canvas_size - side_margin * 2)

    scale = min(available_w / product_w, available_h / product_h) * fill_ratio
    new_w = max(1, round(product_w * scale))
    new_h = max(1, round(product_h * scale))

    top_y = top_margin + (available_h - new_h) // 2
    return new_w, new_h, top_y


def resize_keep_or_not(img: Image.Image, target_w: int, target_h: int = None,
                        keep_ratio: bool = True) -> Image.Image:
    """Resize image. If keep_ratio, target_h is derived from target_w
    (or vice versa). If not keep_ratio, both target_w and target_h are used
    as-is (stretching allowed)."""
    if keep_ratio:
        w, h = img.size
        if target_h is None:
            ratio = target_w / w
            target_h = round(h * ratio)
        else:
            # target_w given, derive scale from width, ignore given height
            ratio = target_w / w
            target_h = round(h * ratio)
        return img.resize((max(1, target_w), max(1, target_h)), Image.LANCZOS)
    else:
        if target_h is None:
            target_h = target_w
        return img.resize((max(1, target_w), max(1, target_h)), Image.LANCZOS)


def paste_rgba(canvas: Image.Image, element: Image.Image, x: int, y: int):
    canvas.alpha_composite(element, (int(x), int(y)))


def build_composite(args) -> Image.Image:
    canvas_size = args.canvas_size
    canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))

    # Auto-fill any logo sizing/position the user didn't specify, as
    # proportions of canvas size -- so only --logo1/--logo2 (the file) is
    # actually required, everything else has a sensible default.
    logo1_size = args.logo1_size if args.logo1_size is not None else round(canvas_size * 0.22)
    logo1_top = args.logo1_top if args.logo1_top is not None else round(canvas_size * 0.02)
    logo1_left = args.logo1_left if args.logo1_left is not None else round(canvas_size * 0.02)
    logo2_size = args.logo2_size if args.logo2_size is not None else round(canvas_size * 0.4)
    logo2_bottom = args.logo2_bottom if args.logo2_bottom is not None else round(canvas_size * 0.03)

    # ---- Pre-compute logo footprints (needed before placing the product) ----
    logo1_img = None
    logo1_bottom_edge = 0
    if args.logo1:
        logo1_img = load_rgba(args.logo1)
        logo1_img = resize_keep_or_not(
            logo1_img, logo1_size, args.logo1_size_h,
            keep_ratio=not args.logo1_stretch,
        )
        logo1_bottom_edge = logo1_top + logo1_img.height

    logo2_img = None
    logo2_top_edge = canvas_size
    if args.logo2:
        logo2_img = load_rgba(args.logo2)
        logo2_img = resize_keep_or_not(
            logo2_img, logo2_size, args.logo2_size_h,
            keep_ratio=not args.logo2_stretch,
        )
        logo2_top_edge = canvas_size - logo2_bottom - logo2_img.height

    # ---- Product ----
    product = load_rgba(args.product)

    if args.force_remove_bg or not has_transparency(product):
        detected_bg = sample_bg_color(product)
        product = remove_background(product, method=args.bg_removal, model=args.bg_model)
        product = defringe_edges(product, bg_color=detected_bg)
        if args.harden_alpha:
            product = harden_alpha(product, threshold=args.alpha_threshold)
        product = erode_alpha(product, px=args.edge_erode)
        if args.clear_region:
            product = clear_regions(product, args.clear_region)
        if args.keep_largest_only:
            product = keep_largest_object(product)

    product = crop_to_content(product)

    if args.debug:
        debug_path = Path(args.output_debug_dir) if getattr(args, "output_debug_dir", None) else Path(".")
        debug_path.mkdir(parents=True, exist_ok=True)
        # rembg (and some other removal methods) zero out the RGB color -- not
        # just alpha -- for pixels it treats as background, so saving `product`
        # as-is can show solid black in any viewer that doesn't render alpha
        # correctly, even though the real output (composited onto white
        # later) is unaffected. Flatten onto white here too, so the debug
        # preview always matches what you'll actually get.
        debug_preview = Image.new("RGBA", product.size, (255, 255, 255, 255))
        debug_preview.alpha_composite(product)
        debug_preview.convert("RGB").save(debug_path / f"debug_{Path(args.product).stem}_cropped.png")

    p_w, p_h = product.size

    # Resolve --product-size (px or percent) against the now-known canvas size.
    product_size_px = None
    if args.product_size is not None:
        kind, val = args.product_size
        product_size_px = val if kind == "px" else round(val * canvas_size)

    if args.auto_position:
        # Auto-fit the product into the space left over by the logos —
        # centered, with margins, never overlapping either logo.
        new_w, new_h, auto_top = compute_auto_layout(
            p_w, p_h, canvas_size, logo1_bottom_edge, logo2_top_edge,
            fill_ratio=args.fill_ratio,
        )
        # Explicit user values still win if given.
        if product_size_px:
            if p_w >= p_h:
                scale = product_size_px / p_w
            else:
                scale = product_size_px / p_h
            new_w = max(1, round(p_w * scale))
            new_h = max(1, round(p_h * scale))
        prod_top = args.product_top if args.product_top is not None else auto_top
    else:
        # Manual mode (old behavior): explicit size + top, or simple defaults.
        target = product_size_px if product_size_px else round(canvas_size * 0.75)
        if p_w >= p_h:
            scale = target / p_w
        else:
            scale = target / p_h
        new_w = max(1, round(p_w * scale))
        new_h = max(1, round(p_h * scale))
        prod_top = args.product_top if args.product_top is not None else 100

    product = product.resize((new_w, new_h), Image.LANCZOS)

    # Position: horizontally centered, vertical position from above
    prod_x = (canvas_size - new_w) // 2
    paste_rgba(canvas, product, prod_x, prod_top)

    # ---- Logo 1 (top-left area, user controls distance from top & left) ----
    if logo1_img:
        paste_rgba(canvas, logo1_img, logo1_left, logo1_top)

    # ---- Logo 2 (center bottom, user controls distance from bottom) ----
    if logo2_img:
        l2_w, l2_h = logo2_img.size
        l2_x = (canvas_size - l2_w) // 2
        l2_y = canvas_size - logo2_bottom - l2_h
        paste_rgba(canvas, logo2_img, l2_x, l2_y)

    return canvas


def size_or_percent(value: str):
    """Parse a CLI value that's either a plain pixel count ('700') or a
    percentage of canvas size ('70%'). Returns ('px', int) or ('pct', float
    0-1) so the caller can resolve it once --canvas-size is known."""
    value = value.strip()
    if value.endswith("%"):
        pct = float(value[:-1]) / 100.0
        return ("pct", pct)
    return ("px", int(value))


def parse_args():
    p = argparse.ArgumentParser(
        description="ProductShot -- turn a product photo + 2 logos into a clean, "
                     "web-ready square .webp image."
    )
    p.add_argument("--product", help="Path to a single product image.")
    p.add_argument("--output", help="Output path (.webp) for a single product image.")

    p.add_argument("--input-dir", help="Folder of product images to batch process.")
    p.add_argument("--output-dir", help="Folder to save processed images into (used with --input-dir).")

    p.add_argument("--canvas-size", type=int, default=1030,
                    help="Final square canvas size in px (e.g. 1030 or 720). Default 1030.")

    p.add_argument("--force-remove-bg", action="store_true",
                    help="Force background removal even if image already has transparency.")
    p.add_argument("--u2net-dir", default=None,
                    help="Folder containing already-downloaded model file(s) -- despite the name "
                         "(inherited from rembg's env var), this is the shared directory for ALL "
                         "rembg models, both u2net.onnx and isnet-general-use.onnx. Usually not "
                         "needed -- the script auto-detects it in a 'models/' subfolder or "
                         "directly next to this script (or the current folder).")
    p.add_argument("--bg-removal", choices=["auto", "rembg", "flood"], default="auto",
                    help="Background removal method. 'auto' uses rembg if installed, else falls "
                         "back to a simple corner-based remover. 'rembg' forces rembg (errors if "
                         "not installed). 'flood' forces the simple corner-based remover (good for "
                         "plain/white studio photos, no extra install needed). Default: auto.")
    p.add_argument("--bg-model", choices=["u2net", "isnet-general-use"], default="u2net",
                    help="Which rembg AI model to use. 'u2net' (default) is faster and usually "
                         "fine. 'isnet-general-use' can pick up thin/reflective details -- e.g. a "
                         "shiny chrome chair leg nearly matching a white background -- that u2net "
                         "sometimes drops entirely. If a specific part keeps vanishing from your "
                         "output, try switching this for that photo. Downloads its own ~179MB "
                         "model file on first use (same auto-detection/models/ folder as u2net).")
    p.add_argument("--harden-alpha", dest="harden_alpha", action="store_true",
                    default=False,
                    help="Binarize the cutout mask (every pixel fully kept or fully dropped, "
                         "nothing in-between). This can stop faint haze from tinting the white "
                         "background gray, but it also removes soft anti-aliasing on the product's "
                         "own real edges, which usually looks worse overall. Off by default -- try "
                         "it only if you specifically have a background-tint problem, not for "
                         "leftover text/watermarks (this does not remove those, see --clear-region).")
    p.add_argument("--alpha-threshold", type=int, default=128,
                    help="Cutoff (0-255) used by --harden-alpha: pixels at/above this alpha are "
                         "kept fully opaque, below it are dropped fully transparent. Lower = keeps "
                         "more faint detail (but more haze risk); higher = cleaner background (but "
                         "may cut soft/faint parts of the product too). Default 128.")
    p.add_argument("--edge-erode", type=int, default=1,
                    help="Shrink the cut-out edge inward by this many pixels to remove any "
                         "leftover background-color fringe/border. Default 1. Set to 0 to "
                         "disable, or 2 if you still see a thin border.")
    p.add_argument("--clear-region", action="append", type=lambda s: tuple(float(x) for x in s.split(",")),
                    default=None,
                    help="Force-clear a rectangular region so it's never treated as part of the "
                         "product -- use for template graphics (size labels, watermarks) that "
                         "background removal mistakes for the product. Format: 'x1,y1,x2,y2' as "
                         "fractions of the image (0.0-1.0), e.g. --clear-region 0.3,0.6,0.85,0.85 "
                         "for a label in the bottom-center area. Can be passed multiple times for "
                         "multiple regions (e.g. one for a size label, one for a bottom watermark).")
    p.add_argument("--no-keep-largest-only", dest="keep_largest_only", action="store_false",
                    default=True,
                    help="By default, only the single largest connected shape in the cut-out is "
                         "kept -- this discards stray leftovers like watermark text, size labels, "
                         "or small marks near the product that background removal missed. Pass "
                         "this flag to disable that and keep everything the removal step found.")
    p.add_argument("--debug", action="store_true",
                    help="Save a cropped preview of what was detected as 'the object' for each "
                         "image, so you can check the detection is working. Saved next to output "
                         "as debug_<name>_cropped.png.")

    p.add_argument("--auto-position", action="store_true", default=True,
                    help="Automatically size and vertically position the product to best use "
                         "the space left over by the two logos (centered, margins, no overlap). "
                         "On by default. --product-size and --product-top still override it "
                         "individually if given.")
    p.add_argument("--no-auto-position", dest="auto_position", action="store_false",
                    help="Disable auto-positioning; use plain fixed --product-size/--product-top "
                         "(or the old 75%%-of-canvas / 100px-top defaults).")

    p.add_argument("--fill-ratio", type=float, default=0.65,
                    help="How much of the available space (after logo margins) the product "
                         "should fill, when using auto-position. 1.0 = fill it completely "
                         "(default, can look large). Try 0.7-0.8 for more breathing room "
                         "around the product.")
    p.add_argument("--product-size", type=size_or_percent, default=None,
                    help="Max dimension of the product after resizing, aspect ratio kept. "
                         "Accepts a pixel count ('700') or a percentage of --canvas-size "
                         "('70%%'). If omitted, auto-position (default) fits the product to "
                         "the available space; without auto-position, defaults to 75%% of "
                         "--canvas-size.")
    p.add_argument("--product-top", type=int, default=None,
                    help="Distance from top of canvas to top of product (px). If omitted, "
                         "auto-position (default) picks the best vertical placement; without "
                         "auto-position, defaults to 100px.")

    # Logo 1 -- all sizing/position optional; auto-computed from --canvas-size if omitted.
    p.add_argument("--logo1", help="Path to logo 1 (top-left area).")
    p.add_argument("--logo1-size", type=int, default=None,
                    help="Width of logo 1 in px. If omitted, auto-sized to ~22%% of canvas width.")
    p.add_argument("--logo1-size-h", type=int, default=None,
                    help="Height of logo 1 in px. If omitted, derived from ratio (unless --logo1-stretch).")
    p.add_argument("--logo1-top", type=int, default=None,
                    help="Distance from top of canvas to logo 1 (px). If omitted, auto-set to ~2%% of canvas size.")
    p.add_argument("--logo1-left", type=int, default=None,
                    help="Distance from left of canvas to logo 1 (px). If omitted, auto-set to ~2%% of canvas size.")
    p.add_argument("--logo1-stretch", action="store_true",
                    help="Do not keep aspect ratio for logo 1 (use exact width & height).")

    # Logo 2 -- all sizing/position optional; auto-computed from --canvas-size if omitted.
    p.add_argument("--logo2", help="Path to logo 2 (center bottom).")
    p.add_argument("--logo2-size", type=int, default=None,
                    help="Width of logo 2 in px. If omitted, auto-sized to ~40%% of canvas width.")
    p.add_argument("--logo2-size-h", type=int, default=None,
                    help="Height of logo 2 in px. If omitted, derived from ratio (unless --logo2-stretch).")
    p.add_argument("--logo2-bottom", type=int, default=None,
                    help="Distance from bottom of canvas to logo 2 (px). If omitted, auto-set to ~3%% of canvas size.")
    p.add_argument("--logo2-stretch", action="store_true",
                    help="Do not keep aspect ratio for logo 2 (use exact width & height).")

    p.add_argument("--quality", type=int, default=75,
                    help="WebP quality (0-100). Default 75 (matches Photoshop 'lossy, quality 75' "
                         "for small file sizes). Note: even quality=100 is NOT pixel-perfect in "
                         "WebP's lossy mode -- use --lossless for a true, exact-quality copy "
                         "(larger file). Setting --quality 100 automatically enables lossless too.")
    p.add_argument("--lossless", action="store_true",
                    help="Use WebP lossless mode -- exact quality, no compression artifacts, but "
                         "noticeably bigger files. Recommended if 'quality 100' still looks soft.")
    p.add_argument("--background", default="white",
                    help="Background color for the final image, e.g. 'white' or '#ffffff'. "
                         "Default 'white' (solid, no transparency — needed for web upload). "
                         "Pass --background none to keep transparency instead.")

    return p.parse_args()


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif", ".gif"}


def process_one(product_path: Path, output_path: Path, args):
    args.product = str(product_path)
    args.output_debug_dir = str(output_path.parent)
    canvas = build_composite(args)

    bg_color = None if (not args.background or args.background.lower() == "none") else args.background
    if bg_color:
        bg = Image.new("RGBA", canvas.size, bg_color)
        bg.alpha_composite(canvas)
        canvas = bg
        canvas = canvas.convert("RGB")  # no alpha needed once flattened onto a solid color -> smaller file
    else:
        # Transparent output: rembg (and other steps) can leave RGB=(0,0,0)
        # under fully-transparent pixels instead of a neutral color. Alpha
        # correctly marks them invisible, but if anything downstream ever
        # mishandles alpha, that shows up as solid black instead of nothing.
        # Force a neutral white RGB under any fully-transparent pixel so
        # that failure mode can't happen, even in transparent-output mode.
        arr = np.array(canvas)
        transparent = arr[:, :, 3] == 0
        arr[transparent, 0:3] = 255
        canvas = Image.fromarray(arr, "RGBA")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    use_lossless = args.lossless or args.quality >= 100
    canvas.save(
        output_path, "WEBP",
        quality=args.quality,
        method=6,        # slowest but best compression -> smallest file for a given quality/mode
        lossless=use_lossless,
    )
    size_kb = output_path.stat().st_size / 1024
    print(f"Saved: {output_path}  ({canvas.width}x{canvas.height}, {size_kb:.0f} KB)")


def main():
    args = parse_args()

    if args.u2net_dir:
        model_file = Path(args.u2net_dir) / "u2net.onnx"
        if not model_file.is_file():
            sys.exit(f"Error: no u2net.onnx found in {args.u2net_dir}")
        os.environ["U2NET_HOME"] = str(Path(args.u2net_dir).resolve())

    print(
        f"Background removal method: {args.bg_removal}"
        + ("" if REMBG_AVAILABLE else "  (rembg NOT installed in this environment"
                                        " — using fallback unless --bg-removal rembg is forced)")
    )
    if REMBG_AVAILABLE and os.environ.get("U2NET_HOME"):
        print(f"Using u2net model from: {os.environ['U2NET_HOME']}")

    for logo_path in (args.logo1, args.logo2):
        if logo_path and not Path(logo_path).exists():
            sys.exit(f"Error: logo image not found: {logo_path}")

    if args.input_dir:
        if not args.output_dir:
            sys.exit("Error: --output-dir is required when using --input-dir.")

        in_dir = Path(args.input_dir)
        out_dir = Path(args.output_dir)
        if not in_dir.is_dir():
            sys.exit(f"Error: input folder not found: {in_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)

        files = sorted(
            f for f in in_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            sys.exit(f"No images found in {in_dir}")

        print(f"Found {len(files)} image(s) in {in_dir}")
        for f in files:
            out_path = out_dir / (f.stem + ".webp")
            try:
                process_one(f, out_path, args)
            except Exception as e:
                print(f"Failed on {f.name}: {e}", file=sys.stderr)

    elif args.product and args.output:
        if not Path(args.product).exists():
            sys.exit(f"Error: product image not found: {args.product}")
        args.output_debug_dir = str(Path(args.output).parent)
        process_one(Path(args.product), Path(args.output), args)

    else:
        sys.exit(
            "Error: provide either --product and --output (single file) "
            "or --input-dir and --output-dir (batch)."
        )


if __name__ == "__main__":
    main()