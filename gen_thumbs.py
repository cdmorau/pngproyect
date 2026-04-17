#!/usr/bin/env python3
"""Genera thumbnails PNG de cada panel para inspección visual."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'lib_kumiko'))
from lib.page import Page as KumikoPage
from PIL import Image
import numpy as np

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
ORIGINAL_DIR = os.path.join(SCRIPT_DIR, 'original')
THUMBS_DIR   = os.path.join(SCRIPT_DIR, 'panel_thumbs')
os.makedirs(THUMBS_DIR, exist_ok=True)

files = sorted([f for f in os.listdir(ORIGINAL_DIR) if f.startswith('page_') and f.endswith('.jpeg')])

global_idx = 0
manifest = []   # list of {panel_id, page, page_panel, path}

for page_num, fname in enumerate(files, start=1):
    path = os.path.join(ORIGINAL_DIR, fname)
    img  = Image.open(path)
    page = KumikoPage(path, numbering='ltr')
    info = page.get_infos()
    panels = sorted([(x, y, x+w, y+h) for x, y, w, h in info['panels']], key=lambda p: (p[1]//30, p[0]))
    for pi, (x0, y0, x1, y1) in enumerate(panels, start=1):
        global_idx += 1
        crop = img.crop((x0, y0, x1, y1))
        # thumbnail max 200px
        crop.thumbnail((200, 200), Image.LANCZOS)
        out = os.path.join(THUMBS_DIR, f'p{global_idx:03d}.png')
        crop.save(out)
        manifest.append({'id': global_idx, 'page': page_num, 'page_panel': pi, 'path': out})
    print(f'  page {page_num:02d}/{len(files)}: {len(panels)} panels')

with open(os.path.join(SCRIPT_DIR, 'panel_manifest.json'), 'w') as f:
    json.dump(manifest, f, indent=2)
print(f'\nDone: {global_idx} thumbnails → {THUMBS_DIR}')
