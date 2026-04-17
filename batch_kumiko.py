#!/usr/bin/env python3
"""
batch_kumiko.py — Rename, rotate, detect panels, vectorize SVGs, and deploy.

Pipeline:
  Phase 1 — Rename  : *.jpeg → page_01.jpeg … page_NN.jpeg (sorted alphabetically)
  Phase 2 — Rotate  : 90° clockwise, in-place
  Phase 3 — Kumiko  : panel detection + potrace → batch_output/panel_NNN.svg
  Phase 4 — Deploy  : copy SVGs to app images dir + update IMG_COUNT in designer.html
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
ORIGINAL_DIR = os.path.join(SCRIPT_DIR, "original")
BATCH_OUT    = os.path.join(SCRIPT_DIR, "batch_output")

APP_IMAGES_DIR  = os.path.join(SCRIPT_DIR, "..", "reference", "panel_tshirts",
                                "client", "public", "images")
DESIGNER_HTML   = os.path.join(SCRIPT_DIR, "..", "reference", "panel_tshirts",
                                "client", "public", "designer.html")
EXISTING_PANELS = 26          # Panel Web-01 … Panel Web-26 already in app
INK_THRESHOLD   = 128

sys.path.insert(0, os.path.join(SCRIPT_DIR, "lib_kumiko"))
from lib.page import Page as KumikoPage


# ── helpers ──────────────────────────────────────────────────────────────────

def check_potrace():
    if subprocess.run(['which', 'potrace'], capture_output=True).returncode != 0:
        print("ERROR: potrace not found. Install with: brew install potrace")
        sys.exit(1)


def tight_crop(binary_crop, margin=4):
    """Crop binary array to tight bounds of ink pixels."""
    rows = np.any(binary_crop, axis=1)
    cols = np.any(binary_crop, axis=0)
    if not rows.any() or not cols.any():
        return binary_crop  # all-white — keep as-is
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    r0 = max(0, r0 - margin)
    r1 = min(binary_crop.shape[0] - 1, r1 + margin)
    c0 = max(0, c0 - margin)
    c1 = min(binary_crop.shape[1] - 1, c1 + margin)
    return binary_crop[r0:r1 + 1, c0:c1 + 1]


def vectorize_to_svg(binary_crop, output_svg_path, label="?"):
    """Binarize a numpy bool array and run potrace."""
    binary_crop = tight_crop(binary_crop)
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
            print(f"    [!] potrace error ({label}): {result.stderr.strip()}")
            return False
    finally:
        os.unlink(tmp_path)
    return True


def detect_panels(image_path):
    """Return list of (x0, y0, x1, y1) panel bboxes via Kumiko."""
    page = KumikoPage(image_path, numbering='ltr')
    info = page.get_infos()
    boxes = []
    for x, y, w, h in info['panels']:
        boxes.append((x, y, x + w, y + h))
    boxes.sort(key=lambda p: (p[1] // 30, p[0]))
    return boxes


# ── Phase 1: Rename ───────────────────────────────────────────────────────────

def phase1_rename():
    print("\n═══ Phase 1: Rename ═══")
    files = sorted(
        [f for f in os.listdir(ORIGINAL_DIR) if f.lower().endswith('.jpeg')],
        key=str.lower
    )
    if not files:
        print("  No .jpeg files found in original/")
        sys.exit(1)

    renamed = []
    for idx, fname in enumerate(files, start=1):
        new_name = f"page_{idx:02d}.jpeg"
        src = os.path.join(ORIGINAL_DIR, fname)
        dst = os.path.join(ORIGINAL_DIR, new_name)
        if src != dst:
            os.rename(src, dst)
        renamed.append(new_name)
        print(f"  {fname:50s} → {new_name}")

    print(f"\n  Renamed {len(renamed)} files.")
    return renamed


# ── Phase 2: Rotate ───────────────────────────────────────────────────────────

def phase2_rotate(renamed):
    print("\n═══ Phase 2: Rotate 90° CW ═══")
    for fname in renamed:
        path = os.path.join(ORIGINAL_DIR, fname)
        img  = Image.open(path)
        # rotate(-90) = 90° clockwise
        rotated = img.rotate(-90, expand=True)
        rotated.save(path)
        print(f"  {fname}: {img.size} → {rotated.size}")
    print(f"\n  Rotated {len(renamed)} files.")


# ── Phase 3: Kumiko + potrace ─────────────────────────────────────────────────

def phase3_kumiko(renamed):
    print("\n═══ Phase 3: Kumiko panel detection + vectorization ═══")
    os.makedirs(BATCH_OUT, exist_ok=True)

    global_idx   = 0   # cumulative panel counter
    page_summary = []

    for page_num, fname in enumerate(renamed, start=1):
        image_path = os.path.join(ORIGINAL_DIR, fname)
        print(f"\n  [{page_num:02d}/{len(renamed):02d}] {fname}")

        img  = Image.open(image_path)
        gray = np.array(img.convert('L'))
        binary = gray < INK_THRESHOLD
        H, W = gray.shape
        print(f"    Size: {W}×{H} px")

        panels = detect_panels(image_path)
        print(f"    Panels detected: {len(panels)}")

        for panel_idx, (x0, y0, x1, y1) in enumerate(panels, start=1):
            global_idx += 1
            crop    = binary[y0:y1, x0:x1]
            svg_out = os.path.join(BATCH_OUT, f"panel_{global_idx:03d}.svg")
            label   = f"page{page_num:02d}_p{panel_idx}"
            ok      = vectorize_to_svg(crop, svg_out, label)
            status  = "✓" if ok else "✗"
            print(f"    {status} panel_{global_idx:03d}.svg  ({x1-x0}×{y1-y0}px)")

        page_summary.append((fname, len(panels)))

    print(f"\n  Total panels vectorized: {global_idx}")
    return global_idx, page_summary


# ── Phase 4: Deploy ───────────────────────────────────────────────────────────

def phase4_deploy(total_new):
    print("\n═══ Phase 4: Deploy to app ═══")
    app_images = os.path.realpath(APP_IMAGES_DIR)
    os.makedirs(app_images, exist_ok=True)

    deployed = 0
    for n in range(1, total_new + 1):
        src      = os.path.join(BATCH_OUT, f"panel_{n:03d}.svg")
        dest_num = EXISTING_PANELS + n
        dst      = os.path.join(app_images, f"Panel Web-{dest_num:02d}.svg")
        if os.path.exists(src):
            shutil.copy2(src, dst)
            deployed += 1
            print(f"  panel_{n:03d}.svg → Panel Web-{dest_num:02d}.svg")
        else:
            print(f"  [!] Missing: {src}")

    new_total = EXISTING_PANELS + deployed
    print(f"\n  Deployed {deployed} SVGs. New total: {new_total} panels.")

    # Update IMG_COUNT in designer.html
    html_path = os.path.realpath(DESIGNER_HTML)
    with open(html_path, 'r', encoding='utf-8') as f:
        html = f.read()

    updated = re.sub(
        r'const IMG_COUNT\s*=\s*\d+;',
        f'const IMG_COUNT = {new_total};',
        html
    )
    if updated == html:
        print(f"  [!] Could not find 'const IMG_COUNT = ...' in designer.html")
    else:
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(updated)
        print(f"  designer.html: IMG_COUNT updated → {new_total}")

    return new_total


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--reprocess', action='store_true',
                    help='Skip rename/rotate (phases 1-2) — reuse existing page_XX.jpeg files')
    args = ap.parse_args()

    check_potrace()

    if args.reprocess:
        renamed = sorted(
            [f for f in os.listdir(ORIGINAL_DIR) if f.startswith('page_') and f.endswith('.jpeg')]
        )
        print(f"[--reprocess] Skipping rename/rotate. Found {len(renamed)} page_XX.jpeg files.")
    else:
        renamed = phase1_rename()
        phase2_rotate(renamed)

    total_new, summary = phase3_kumiko(renamed)
    new_total          = phase4_deploy(total_new)

    print("\n" + "═" * 54)
    print(f"  Pages processed : {len(renamed)}")
    print(f"  New SVG panels  : {total_new}")
    print(f"  App IMG_COUNT   : {new_total}  (was {EXISTING_PANELS})")
    print(f"  SVGs saved to   : {os.path.realpath(APP_IMAGES_DIR)}")
    print("═" * 54)
    print("\nAll done. Reload the designer app to see the new panels.")


if __name__ == '__main__':
    main()
