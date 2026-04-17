#!/usr/bin/env python3
"""
split_panels.py — Comic panel splitter and SVG vectorizer.

Uses a hybrid approach:
  1. Structural separators (white gutters, thick borders) for major divisions
  2. OpenCV contour detection for complex freeform panel regions

Output stages:
  stage1/  — Full image SVG
  stage2/  — Panel division visualization + cropped originals
  stage3/  — Individual panel SVGs
"""

import argparse
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d, label as sp_label
from scipy.signal import find_peaks


INPUT_PATH = os.path.join(os.path.dirname(__file__), "original", "original.jpg")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")

PANEL_COLORS = [
    (255, 0, 0), (0, 0, 255), (0, 180, 0), (255, 140, 0),
    (160, 0, 200), (0, 200, 200), (200, 0, 120), (200, 200, 0),
    (0, 200, 80), (128, 80, 0), (80, 80, 200), (200, 80, 80),
]


# ─── Separator utilities ─────────────────────────────────────────────────────

def max_white_run(col):
    """Max consecutive True run in a 1-D boolean array."""
    best = cur = 0
    for v in col:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def find_white_gutters(gray, x0, x1):
    """Find horizontal white gutter bands. Returns list of (y_start, y_end)."""
    content = gray[:, x0:x1]
    vw = (content > 200).astype(float).mean(axis=1)
    vw_smooth = gaussian_filter1d(vw, sigma=3)

    bands = []
    in_band, start = False, 0
    for i in range(len(vw_smooth)):
        if vw_smooth[i] > 0.90 and not in_band:
            start, in_band = i, True
        elif vw_smooth[i] <= 0.90 and in_band:
            if i - start >= 8:
                bands.append((start, i))
            in_band = False
    if in_band and len(vw_smooth) - start >= 8:
        bands.append((start, len(vw_smooth)))
    return bands


def find_dark_border(gray, x0, x1, y_start, y_end, min_dist=100):
    """Find the strongest dark horizontal border in a region. Returns (bs, be) or None."""
    content = gray[y_start:y_end, x0:x1]
    brightness = content.astype(float).mean(axis=1) / 255.0
    br_smooth = gaussian_filter1d(brightness, sigma=5)
    n = len(br_smooth)

    search_s = min_dist
    search_e = n - min_dist
    if search_e <= search_s:
        return None

    segment = br_smooth[search_s:search_e]
    trough_rel = int(np.argmin(segment))
    trough_y = search_s + trough_rel
    trough_val = br_smooth[trough_y]

    flank_above = br_smooth[max(0, trough_y - 60):trough_y].mean()
    flank_below = br_smooth[trough_y + 1:min(n, trough_y + 61)].mean()
    contrast = min(flank_above, flank_below) - trough_val

    if contrast < 0.05:
        return None

    threshold = min(flank_above, flank_below) - 0.04
    bs = trough_y
    while bs > 0 and br_smooth[bs - 1] < threshold:
        bs -= 1
    be = trough_y + 1
    while be < n and br_smooth[be] < threshold:
        be += 1

    width = be - bs
    if 5 <= width <= 60:
        return (y_start + bs, y_start + be)
    return None


def find_col_separators(gray, y0, y1, x0, x1, min_run_frac=0.40):
    """Find vertical separator columns using max-white-run. Returns list of x positions."""
    region = gray[y0:y1, x0:x1]
    h, w = region.shape
    min_run = max(80, int(h * min_run_frac))

    run_profile = np.zeros(w)
    for cx in range(w):
        col_white = region[:, cx] > 160
        run_profile[cx] = max_white_run(col_white)

    run_smooth = gaussian_filter1d(run_profile, sigma=5)
    peaks, props = find_peaks(run_smooth, distance=40, prominence=15)

    valid = []
    col_bright = gaussian_filter1d(region.astype(float).mean(axis=0), sigma=5)

    for i, px in enumerate(peaks):
        if run_smooth[px] < min_run:
            continue
        # Contrast check
        ls, le = max(0, px - 40), max(0, px - 8)
        rs, re = min(w, px + 8), min(w, px + 40)
        if le <= ls or re <= rs:
            continue
        left_m = col_bright[ls:le].mean()
        right_m = col_bright[rs:re].mean()
        peak_v = col_bright[px]
        if peak_v - left_m >= 8 and peak_v - right_m >= 8:
            valid.append(x0 + px)

    return valid


# ─── Contour-based panel detection ───────────────────────────────────────────

def find_contour_panels(gray, x0, y0, x1, y1, min_area=2000, min_side=40):
    """Find panel rectangles within a region using OpenCV contour detection."""
    region = gray[y0:y1, x0:x1]

    binary = cv2.adaptiveThreshold(
        region, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 21, 10
    )
    dilated = cv2.dilate(binary, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    cands = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        x, y, w, h = cv2.boundingRect(cnt)
        if area < min_area or w < min_side or h < min_side or area > (x1 - x0) * (y1 - y0) * 0.8:
            continue
        rect = area / (w * h) if w * h > 0 else 0
        approx = cv2.approxPolyDP(cnt, 0.03 * cv2.arcLength(cnt, True), True)
        if rect > 0.4 and len(approx) <= 12:
            cands.append((x + x0, y + y0, x + x0 + w, y + y0 + h, area, rect))

    # NMS: prefer smaller, non-overlapping panels
    cands.sort(key=lambda c: c[4])
    selected = []
    for c in cands:
        box = c[:4]
        skip = False
        for s in selected:
            sb = s[:4]
            ix1, iy1 = max(box[0], sb[0]), max(box[1], sb[1])
            ix2, iy2 = min(box[2], sb[2]), min(box[3], sb[3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            ba = (box[2] - box[0]) * (box[3] - box[1])
            sa = (sb[2] - sb[0]) * (sb[3] - sb[1])
            if ba > 0 and inter / ba > 0.5:
                skip = True; break
            if sa > 0 and inter / sa > 0.5:
                skip = True; break
            union = ba + sa - inter
            if union > 0 and inter / union > 0.3:
                skip = True; break
        if not skip:
            selected.append(c)

    return [(x0, y0, x1, y1) for x0, y0, x1, y1, _, _ in selected]


# ─── Main panel detection ────────────────────────────────────────────────────

def detect_panels(gray, content_x0=34, content_x1=None):
    """Detect all panels using hybrid approach."""
    H, W = gray.shape
    if content_x1 is None:
        content_x1 = W - 20

    panels = []

    # ── Step 1: Find main horizontal white gutter ────────────────────────────
    gutters = find_white_gutters(gray, content_x0, content_x1)
    # Find the gutter that best splits the image (closest to center)
    main_gutter = None
    best_dist = H
    for gs, ge in gutters:
        if gs > 50 and (H - ge) > 50:
            dist = abs((gs + ge) / 2 - H / 2)
            if dist < best_dist:
                best_dist = dist
                main_gutter = (gs, ge)

    if main_gutter is None:
        # No gutter found — treat whole image as one section
        return find_contour_panels(gray, content_x0, 0, content_x1, H)

    gutter_y0, gutter_y1 = main_gutter

    # ── Step 2: Top section — find structural separators ─────────────────────
    top_y0, top_y1 = 0, gutter_y0

    # Find vertical separators in top section (full height)
    top_vseps = find_col_separators(gray, top_y0, top_y1, content_x0, content_x1)

    # Find the strongest left-side vertical separator (between text/fish and right panels)
    # Look for the separator with the longest white run
    best_vsep = None
    best_run = 0
    for vx in top_vseps:
        col_white = gray[top_y0:top_y1, vx] > 160
        run = max_white_run(col_white)
        if run > best_run:
            best_run = run
            best_vsep = vx

    if best_vsep and best_run > (top_y1 - top_y0) * 0.40:
        # Split top section into LEFT (structural) and RIGHT (contour-based)
        left_x = best_vsep

        # LEFT portion: find horizontal border and sub-column separator
        border = find_dark_border(gray, content_x0, left_x, top_y0, top_y1, min_dist=80)

        if border:
            bord_y0, bord_y1 = border
            # Upper-left: text + fish (find column separator)
            ul_vseps = find_col_separators(gray, top_y0, bord_y0, content_x0, left_x, min_run_frac=0.65)

            if ul_vseps:
                # Split into individual panels
                prev = content_x0
                for vx in ul_vseps:
                    if vx - prev >= 50:
                        panels.append((prev, top_y0, vx, bord_y0))
                    prev = vx
                if left_x - prev >= 50:
                    panels.append((prev, top_y0, left_x, bord_y0))
            else:
                panels.append((content_x0, top_y0, left_x, bord_y0))

            # Lower-left: bird panel
            if top_y1 - bord_y1 >= 50:
                panels.append((content_x0, bord_y1, left_x, top_y1))
        else:
            # No horizontal border — left is one tall panel
            panels.append((content_x0, top_y0, left_x, top_y1))

        # RIGHT portion: use contour detection for complex freeform layout
        right_panels = find_contour_panels(gray, left_x, top_y0, content_x1, top_y1)
        panels.extend(right_panels)
    else:
        # No strong vertical separator — use contour detection for entire top
        top_panels = find_contour_panels(gray, content_x0, top_y0, content_x1, top_y1)
        panels.extend(top_panels)

    # ── Step 3: Bottom section — simple column split ─────────────────────────
    bot_y0 = gutter_y1
    bot_vseps = find_col_separators(gray, bot_y0, H, content_x0, content_x1)

    prev = content_x0
    for vx in bot_vseps:
        if vx - prev >= 50:
            panels.append((prev, bot_y0, vx, H))
        prev = vx
    if content_x1 - prev >= 50:
        panels.append((prev, bot_y0, content_x1, H))

    # Sort: top-to-bottom, left-to-right
    panels.sort(key=lambda p: (p[1] // 30, p[0]))
    return panels


# ─── SVG generation ──────────────────────────────────────────────────────────

def vectorize_panel(binary_crop, output_svg_path, panel_idx=0):
    uint8 = np.where(binary_crop, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(uint8, mode='L').convert('1')
    with tempfile.NamedTemporaryFile(suffix='.bmp', delete=False) as tmp:
        tmp_path = tmp.name
    try:
        pil_img.save(tmp_path)
        result = subprocess.run(
            ['potrace', '--svg', '--output', output_svg_path, tmp_path],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            print(f"  [!] potrace error on panel {panel_idx}: {result.stderr.strip()}")
            return False
    finally:
        os.unlink(tmp_path)
    return True


# ─── Stage functions ─────────────────────────────────────────────────────────

def stage1_full_svg(binary, output_dir):
    s1 = os.path.join(output_dir, "stage1")
    os.makedirs(s1, exist_ok=True)
    out = os.path.join(s1, "full_image.svg")
    print(f"  Vectorizing full image → {out}")
    vectorize_panel(binary, out)
    print(f"  Done.")


def stage2_visualization(img, panels, output_dir):
    s2 = os.path.join(output_dir, "stage2")
    os.makedirs(s2, exist_ok=True)

    grid_img = img.copy().convert('RGB')
    draw = ImageDraw.Draw(grid_img)
    for idx, (x0, y0, x1, y1) in enumerate(panels):
        color = PANEL_COLORS[idx % len(PANEL_COLORS)]
        for t in range(3):
            draw.rectangle([x0 + t, y0 + t, x1 - t, y1 - t], outline=color)
        label = str(idx + 1)
        draw.rectangle([x0 + 4, y0 + 4, x0 + 28, y0 + 22], fill=color)
        draw.text((x0 + 7, y0 + 4), label, fill=(255, 255, 255))

    grid_img.save(os.path.join(s2, "panel_grid.png"))
    print(f"  Annotated grid → {s2}/panel_grid.png")

    for idx, (x0, y0, x1, y1) in enumerate(panels, start=1):
        crop = img.crop((x0, y0, x1, y1))
        crop.save(os.path.join(s2, f"panel_{idx:02d}.png"))
        print(f"  Panel {idx:02d}: ({x0},{y0})→({x1},{y1}) [{x1-x0}×{y1-y0}px]")


def stage3_panel_svgs(binary, panels, output_dir):
    s3 = os.path.join(output_dir, "stage3")
    os.makedirs(s3, exist_ok=True)
    success = 0
    for idx, (x0, y0, x1, y1) in enumerate(panels, start=1):
        crop = binary[y0:y1, x0:x1]
        out = os.path.join(s3, f"panel_{idx:02d}.svg")
        print(f"  Panel {idx:02d}: ({x0},{y0})→({x1},{y1}) [{x1-x0}×{y1-y0}px]")
        if vectorize_panel(crop, out, idx):
            success += 1
    return success


def main():
    parser = argparse.ArgumentParser(description="Split comic panels → SVG")
    parser.add_argument('--ink-threshold', type=int, default=128)
    parser.add_argument('--input', default=INPUT_PATH)
    parser.add_argument('--output-dir', default=OUTPUT_DIR)
    args = parser.parse_args()

    if subprocess.run(['which', 'potrace'], capture_output=True).returncode != 0:
        print("Error: potrace not found. Install with: brew install potrace")
        sys.exit(1)

    print(f"Input : {args.input}")
    print(f"Output: {args.output_dir}\n")

    img = Image.open(args.input)
    gray = np.array(img.convert('L'))
    binary = gray < args.ink_threshold
    H, W = gray.shape
    print(f"Image : {W}×{H} px  |  ink {100 * binary.mean():.1f}%\n")

    print("═══ Stage 1: Full Image SVG ═══")
    stage1_full_svg(binary, args.output_dir)
    print()

    panels = detect_panels(gray)
    print(f"Detected: {len(panels)} panels\n")

    if not panels:
        print("No panels found.")
        sys.exit(1)

    print("═══ Stage 2: Panel Division ═══")
    stage2_visualization(img, panels, args.output_dir)
    print()

    print("═══ Stage 3: Individual Panel SVGs ═══")
    success = stage3_panel_svgs(binary, panels, args.output_dir)
    print()

    print(f"Done: {success}/{len(panels)} SVGs → {args.output_dir}/")


if __name__ == '__main__':
    main()
