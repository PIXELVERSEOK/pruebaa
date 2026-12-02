"""YouTube thumbnail (1280x720) composed with the same visual language as the video -> youtube/miniatura.jpg"""
import os, sys, math
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import *
import scenes

scenes.load_assets()
OUT = os.path.join(BUILD, '..', 'youtube'); os.makedirs(OUT, exist_ok=True)
c = scenes.new_canvas(1.3, 1.0, grid=0.12, beam_amt=1.4, dust=0.5)

# hero, right side, slight tilt + light sweep
spr = scenes.SPR['hero']; v = spr.scaled(1.0, angle=-3)
cx, cy = 1330, 640
blit(c, v.glow(50, C['blue']), cx, cy, 0.65, 'add')
blit(c, v, cx, cy, 1.0)
light_sweep(c, v, cx, cy, v.w * 0.66, C['ice'], 0.32, 120)
# floating components (teardown feel)
for key, x, y, w, ang in (('cpu', 1560, 190, 300, 14), ('gpu', 1680, 1010, 520, -12), ('ssd', 760, 1000, 300, 8)):
    s = scenes.SPR[key]; vv = s.scaled(w / s.w, angle=ang)
    blit(c, vv.glow(24, C['violet']), x, y, 0.55, 'add'); blit(c, vv, x, y, 1.0)
# typography (left)
L = Layer(); L.rect(104, 136, 104 + 330, 194, outline=255, w=2, radius=8); L.finish(c, C['amber'], 0.95, glow=3, glow_gain=0.5)
draw_text(c, 'TEARDOWN', 128, 150, 1.0, 'mono_bold', 34, C['amber'], tracking=8)
kinetic_text(c, 'ASUS PN64', 110, 330, 10, 0, align='left', size=200, fname='black', color=C['white'],
             dy=0, blur=0, glow=C['blue'], glow_gain=0.55, scale_from=1.0, tracking=-2)
kinetic_text(c, 'POR DENTRO', 110, 560, 10, 0, align='left', size=200, fname='black', gradient=(C['blue'], C['violet']),
             dy=0, blur=0, glow=C['violet'], glow_gain=0.55, scale_from=1.0, tracking=-2)
L = Layer(); L.rect(112, 668, 112 + 900, 676, fill=255); L.finish(c, C['amber'], 0.95, glow=3)
draw_text(c, 'CPU · RAM · SSD · GPU', 116, 700, 0.95, 'mono_med', 38, C['ice'], tracking=6)
c = post(c, 0)
img = Image.fromarray((c * 255).astype(np.uint8)).resize((1280, 720), Image.LANCZOS)
img.save(os.path.join(OUT, 'miniatura.jpg'), quality=92)
print('thumbnail ->', os.path.join(OUT, 'miniatura.jpg'), img.size)
