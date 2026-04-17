#!/usr/bin/env python3
"""
split_panels.py — Comic panel splitter and SVG vectorizer.

Uses Kumiko (Sobel + Line Segment Detector + contours) for panel detection,
then vectorizes each panel to SVG using potrace.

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

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH = os.path.join(SCRIPT_DIR, "original", "original.jpg")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")

# Add Kumiko to path
sys.path.insert(0, os.path.join(SCRIPT_DIR, "lib_kumiko"))
from lib.page import Page as KumikoPage

PANEL_COLORS = [
    (255, 0, 0), (0, 0, 255), (0, 180, 0), (255, 140, 0),
    (160, 0, 200), (0, 200, 200), (200, 0, 120), (200, 200, 0),
    (0, 200, 80), (128, 80, 0), (80, 80, 200), (200, 80, 80),
]


# ─── Panel detection via Kumiko ──────────────────────────────────────────────

def detect_panels(image_path):
    """Detect panels using Kumiko (Sobel + LSD + contours).
    Returns list of (x0, y0, x1, y1) bounding boxes."""
    page = KumikoPage(image_path, numbering='ltr')
    info = page.get_infos()

    panels = []
    for x, y, w, h in info['panels']:
        panels.append((x, y, x + w, y + h))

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

    print("Detecting panels (Kumiko)...")
    panels = detect_panels(args.input)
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
