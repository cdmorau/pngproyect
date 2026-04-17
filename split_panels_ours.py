#!/usr/bin/env python3
"""
split_panels.py — Comic panel splitter and SVG vectorizer.

Orientation-independent hybrid approach:
  1. Auto-detect margins and main gutter (H or V)
  2. Structural separators for simple grid sections
  3. OpenCV contour detection for complex freeform sections
"""

import argparse
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


INPUT_PATH = os.path.join(os.path.dirname(__file__), "original", "original.jpg")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")

PANEL_COLORS = [
    (255, 0, 0), (0, 0, 255), (0, 180, 0), (255, 140, 0),
    (160, 0, 200), (0, 200, 200), (200, 0, 120), (200, 200, 0),
    (0, 200, 80), (128, 80, 0), (80, 80, 200), (200, 80, 80),
]


# ─── Utilities ───────────────────────────────────────────────────────────────

def max_white_run(arr):
    best = cur = 0
    for v in arr:
        if v:
            cur += 1
            if cur > best: best = cur
        else:
            cur = 0
    return best


def find_content_bounds(gray, vw_thresh=200, margin_frac=0.85):
    """Auto-detect content area by trimming white margins."""
    H, W = gray.shape
    y0, y1, x0, x1 = 0, H, 0, W

    for y in range(H):
        if (gray[y, :] > vw_thresh).mean() < margin_frac:
            y0 = y; break
    for y in range(H - 1, -1, -1):
        if (gray[y, :] > vw_thresh).mean() < margin_frac:
            y1 = y + 1; break
    for x in range(W):
        if (gray[:, x] > vw_thresh).mean() < margin_frac:
            x0 = x; break
    for x in range(W - 1, -1, -1):
        if (gray[:, x] > vw_thresh).mean() < margin_frac:
            x1 = x + 1; break

    return x0, y0, x1, y1


def find_white_bands(profile, min_width=8, threshold=0.90):
    """Find bands where very-white ratio exceeds threshold."""
    vw = (profile > 200).astype(float)
    vw_smooth = gaussian_filter1d(vw, sigma=3) if len(vw) > 10 else vw

    bands = []
    in_band, start = False, 0
    for i in range(len(vw_smooth)):
        if vw_smooth[i] > threshold and not in_band:
            start, in_band = i, True
        elif vw_smooth[i] <= threshold and in_band:
            if i - start >= min_width:
                bands.append((start, i))
            in_band = False
    if in_band and len(vw_smooth) - start >= min_width:
        bands.append((start, len(vw_smooth)))
    return bands


def find_main_gutter(gray, x0, y0, x1, y1, min_margin=50):
    """Find the strongest white gutter (H or V) within content area.
    Returns ('h', gs, ge) or ('v', gs, ge) or None."""
    region = gray[y0:y1, x0:x1]
    h, w = region.shape

    best = None

    # Horizontal gutters
    row_profile = region.mean(axis=1)
    h_bands = find_white_bands(row_profile)
    for gs, ge in h_bands:
        if gs < min_margin or (h - ge) < min_margin:
            continue
        width = ge - gs
        brightness = row_profile[gs:ge].mean()
        score = width * brightness
        if best is None or score > best[3]:
            best = ('h', y0 + gs, y0 + ge, score)

    # Vertical gutters
    col_profile = region.mean(axis=0)
    v_bands = find_white_bands(col_profile)
    for gs, ge in v_bands:
        if gs < min_margin or (w - ge) < min_margin:
            continue
        width = ge - gs
        brightness = col_profile[gs:ge].mean()
        score = width * brightness
        if best is None or score > best[3]:
            best = ('v', x0 + gs, x0 + ge, score)

    if best is None:
        return None
    return best[:3]


def find_separators_1d(gray_region, axis, min_run_frac=0.40):
    """Find separator positions along given axis using max-white-run.
    axis=0: find column separators (vertical lines)
    axis=1: find row separators (horizontal lines)
    Returns list of positions (in region coordinates)."""
    h, w = gray_region.shape
    if axis == 0:
        n = w
        span = h
    else:
        n = h
        span = w

    min_run = max(80, int(span * min_run_frac))
    run_profile = np.zeros(n)

    for i in range(n):
        if axis == 0:
            line = gray_region[:, i] > 160
        else:
            line = gray_region[i, :] > 160
        run_profile[i] = max_white_run(line)

    run_smooth = gaussian_filter1d(run_profile, sigma=5)
    peaks, props = find_peaks(run_smooth, distance=40, prominence=15)

    valid = []
    # Mean brightness along the separator direction (same length as run_profile)
    if axis == 0:
        bright = gaussian_filter1d(gray_region.astype(float).mean(axis=0), sigma=5)
    else:
        bright = gaussian_filter1d(gray_region.astype(float).mean(axis=1), sigma=5)

    for i, pk in enumerate(peaks):
        if run_smooth[pk] < min_run:
            continue
        ls, le = max(0, pk - 40), max(0, pk - 8)
        rs, re = min(n, pk + 8), min(n, pk + 40)
        if le <= ls or re <= rs:
            continue
        lm = bright[ls:le].mean()
        rm = bright[rs:re].mean()
        pv = bright[pk]
        if pv - lm >= 8 and pv - rm >= 8:
            valid.append(pk)

    return valid


# ─── Contour-based detection ────────────────────────────────────────────────

def find_contour_panels(gray, x0, y0, x1, y1, min_area=2000, min_side=40):
    """Find panel rectangles within a region using OpenCV contours + NMS."""
    region = gray[y0:y1, x0:x1]
    rh, rw = region.shape
    if rh < min_side or rw < min_side:
        return []

    binary = cv2.adaptiveThreshold(
        region, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 21, 10
    )
    dilated = cv2.dilate(binary, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    cands = []
    max_area = rw * rh * 0.8
    for cnt in contours:
        area = cv2.contourArea(cnt)
        x, y, w, h = cv2.boundingRect(cnt)
        if area < min_area or w < min_side or h < min_side or area > max_area:
            continue
        rect = area / (w * h) if w * h > 0 else 0
        approx = cv2.approxPolyDP(cnt, 0.03 * cv2.arcLength(cnt, True), True)
        if rect > 0.4 and len(approx) <= 12:
            cands.append((x + x0, y + y0, x + x0 + w, y + y0 + h, area, rect))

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
            if ba > 0 and inter / ba > 0.5: skip = True; break
            if sa > 0 and inter / sa > 0.5: skip = True; break
            union = ba + sa - inter
            if union > 0 and inter / union > 0.3: skip = True; break
        if not skip:
            selected.append(c)

    return [(a, b, c, d) for a, b, c, d, _, _ in selected]


# ─── Section panel detection ────────────────────────────────────────────────

def find_section_panels(gray, x0, y0, x1, y1):
    """Find panels within a section using white-run grid + contour detection."""
    w, h = x1 - x0, y1 - y0
    if w < 50 or h < 50:
        return []

    region = gray[y0:y1, x0:x1]

    # Find column separators (vertical white-run lines)
    col_seps = find_separators_1d(region, axis=0, min_run_frac=0.40)
    # Find row separators (horizontal white-run lines)
    row_seps = find_separators_1d(region, axis=1, min_run_frac=0.40)

    # Build grid: use BOTH row and column separators
    grid_panels = []

    # Section-wide row bounds
    row_bounds = [0]
    for rs in row_seps:
        if rs - row_bounds[-1] >= 50:
            row_bounds.append(rs)
    row_bounds.append(h)

    # Section-wide column bounds
    col_bounds = [0]
    for cs in col_seps:
        if cs - col_bounds[-1] >= 50:
            col_bounds.append(cs)
    col_bounds.append(w)

    for ri in range(len(row_bounds) - 1):
        ry0, ry1 = row_bounds[ri], row_bounds[ri + 1]
        if ry1 - ry0 < 50:
            continue

        for ci in range(len(col_bounds) - 1):
            cx0, cx1 = col_bounds[ci], col_bounds[ci + 1]
            if cx1 - cx0 < 50:
                continue

            cell_w = cx1 - cx0
            cell_h = ry1 - ry0

            # For narrow cells: refine with per-cell splitting in the short dimension
            if cell_w < 140 and cell_h > 200:
                # Narrow column — look for row splits within
                col_strip = region[ry0:ry1, cx0:cx1]
                sub_seps = find_separators_1d(col_strip, axis=1, min_run_frac=0.50)
                sub_bounds = [0]
                for ss in sub_seps:
                    if ss - sub_bounds[-1] >= 50:
                        sub_bounds.append(ss)
                sub_bounds.append(cell_h)
                for si in range(len(sub_bounds) - 1):
                    sy0, sy1 = sub_bounds[si], sub_bounds[si + 1]
                    if sy1 - sy0 >= 50:
                        grid_panels.append((x0+cx0, y0+ry0+sy0, x0+cx1, y0+ry0+sy1))
            elif cell_h < 140 and cell_w > 200:
                # Short row — look for column splits within
                row_strip = region[ry0:ry1, cx0:cx1]
                sub_seps = find_separators_1d(row_strip, axis=0, min_run_frac=0.50)
                sub_bounds = [0]
                for ss in sub_seps:
                    if ss - sub_bounds[-1] >= 50:
                        sub_bounds.append(ss)
                sub_bounds.append(cell_w)
                for si in range(len(sub_bounds) - 1):
                    sx0, sx1 = sub_bounds[si], sub_bounds[si + 1]
                    if sx1 - sx0 >= 50:
                        grid_panels.append((x0+cx0+sx0, y0+ry0, x0+cx0+sx1, y0+ry1))
            else:
                grid_panels.append((x0 + cx0, y0 + ry0, x0 + cx1, y0 + ry1))

    # Also try contour detection
    contour_panels = find_contour_panels(gray, x0, y0, x1, y1)

    # Choose the approach that gives better results
    if len(grid_panels) >= 2:
        # Grid found a reasonable split — refine each cell with contour detection
        result = []
        for gx0, gy0, gx1, gy1 in grid_panels:
            gw, gh = gx1 - gx0, gy1 - gy0
            cell_area = gw * gh

            sub = find_contour_panels(gray, gx0, gy0, gx1, gy1)

            if len(sub) >= 2:
                # Filter out tiny fragments first
                sub = [p for p in sub if (p[2]-p[0]) >= 50 and (p[3]-p[1]) >= 50]

                if len(sub) >= 2:
                    # Check coverage AND largest panel ratio
                    sub_area = sum((p[2]-p[0])*(p[3]-p[1]) for p in sub)
                    coverage = sub_area / cell_area if cell_area > 0 else 0
                    largest = max((p[2]-p[0])*(p[3]-p[1]) for p in sub)
                    largest_ratio = largest / cell_area if cell_area > 0 else 0

                    # Use contours if they cover well AND at least one panel is substantial
                    if coverage > 0.50 and largest_ratio > 0.15:
                        result.extend(sub)
                        continue

            # Contours don't cover enough — treat cell as single panel
            result.append((gx0, gy0, gx1, gy1))
        return result

    # No grid separators found — try contour detection on whole section
    if contour_panels:
        section_area = w * h
        contour_area = sum((p[2]-p[0])*(p[3]-p[1]) for p in contour_panels)
        if contour_area / section_area > 0.50:
            return [p for p in contour_panels if (p[2]-p[0])>=50 and (p[3]-p[1])>=50]

    # Last resort: entire section is one panel
    return [(x0, y0, x1, y1)]


# ─── Main detection ─────────────────────────────────────────────────────────

def detect_panels(gray):
    H, W = gray.shape
    x0, y0, x1, y1 = find_content_bounds(gray)

    # Find main white gutter
    gutter = find_main_gutter(gray, x0, y0, x1, y1)

    if gutter is None:
        # No gutter — detect panels in full content area
        return find_section_panels(gray, x0, y0, x1, y1)

    direction, gs, ge = gutter

    if direction == 'h':
        sections = [(x0, y0, x1, gs), (x0, ge, x1, y1)]
    else:
        sections = [(x0, y0, gs, y1), (ge, y0, x1, y1)]

    panels = []
    for sx0, sy0, sx1, sy1 in sections:
        panels.extend(find_section_panels(gray, sx0, sy0, sx1, sy1))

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
    for idx, (px0, py0, px1, py1) in enumerate(panels):
        color = PANEL_COLORS[idx % len(PANEL_COLORS)]
        for t in range(3):
            draw.rectangle([px0 + t, py0 + t, px1 - t, py1 - t], outline=color)
        draw.rectangle([px0 + 4, py0 + 4, px0 + 28, py0 + 22], fill=color)
        draw.text((px0 + 7, py0 + 4), str(idx + 1), fill=(255, 255, 255))

    grid_img.save(os.path.join(s2, "panel_grid.png"))
    print(f"  Annotated grid → {s2}/panel_grid.png")

    for idx, (px0, py0, px1, py1) in enumerate(panels, start=1):
        crop = img.crop((px0, py0, px1, py1))
        crop.save(os.path.join(s2, f"panel_{idx:02d}.png"))
        print(f"  Panel {idx:02d}: ({px0},{py0})→({px1},{py1}) [{px1-px0}×{py1-py0}px]")


def stage3_panel_svgs(binary, panels, output_dir):
    s3 = os.path.join(output_dir, "stage3")
    os.makedirs(s3, exist_ok=True)
    success = 0
    for idx, (px0, py0, px1, py1) in enumerate(panels, start=1):
        crop = binary[py0:py1, px0:px1]
        out = os.path.join(s3, f"panel_{idx:02d}.svg")
        print(f"  Panel {idx:02d}: ({px0},{py0})→({px1},{py1}) [{px1-px0}×{py1-py0}px]")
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
