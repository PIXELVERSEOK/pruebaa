"""Chroma-key assets/raw/*_green.png -> assets/cut/*.png and 16:9 photo cards -> assets/photo/*.png"""
import os, sys
import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter, gaussian_filter

BUILD = os.path.dirname(os.path.abspath(__file__))
RAW, OUT, PH = [os.path.join(BUILD, 'assets', d) for d in ('raw', 'cut', 'photo')]
REPO = os.path.abspath(os.path.join(BUILD, '..', '..'))
CUTS = {'pn64_hero_green.png': 'pn64', 'cpu_green.png': 'cpu', 'ram_green.png': 'ram',
        'ssd_green.png': 'ssd', 'gpu_green.png': 'gpu'}
PHOTOS = {'Asus pn64.jpg': 'pn64_desk', 'grafica integrada intel hud.jpg': 'gpu_uhd',
          'intel core 12 generacion.jpg': 'cpu_12gen', 'memoria ram 16gb (2x8).jpg': 'ram_16gb',
          'ssd 480gb.jpg': 'ssd_480'}


def key_green(path):
    a = np.asarray(Image.open(path).convert('RGB')).astype(np.float32) / 255
    h, w, _ = a.shape
    border = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3),
                             a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)])
    bg = border.mean(0)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    greenness = G - np.maximum(R, B)
    bg_green = max(0.15, bg[1] - max(bg[0], bg[2]))
    alpha = np.clip((0.55 * bg_green - greenness) / (0.45 * bg_green), 0, 1)
    alpha = gaussian_filter(minimum_filter(alpha, size=3), 0.8)
    m = np.maximum(R, B)
    spill = np.clip(G - m, 0, None)
    G2 = G - spill * 0.85
    G2 = np.where(alpha < 0.98, np.minimum(G, m + 0.02), G2)
    rgba = np.dstack([R, G2, B, alpha]).astype(np.float32)
    ys, xs = np.where(alpha > 0.02)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return Image.fromarray((rgba[y0:y1, x0:x1] * 255).astype(np.uint8), 'RGBA'), bg


def main(only=None):
    os.makedirs(OUT, exist_ok=True); os.makedirs(PH, exist_ok=True)
    for fn, out in CUTS.items():
        if only and out not in only:
            continue
        im, bg = key_green(os.path.join(RAW, fn))
        im.save(os.path.join(OUT, out + '.png'))
        print(f'{out}: bg={bg.round(2)} -> {im.width}x{im.height}')
    if not only:
        for fn, out in PHOTOS.items():
            im = Image.open(os.path.join(REPO, fn)).convert('RGB')
            w, h = im.size
            tw = w; th = int(w * 9 / 16)
            if th > h:
                th = h; tw = int(h * 16 / 9)
            x0 = (w - tw) // 2; y0 = (h - th) // 2
            im.crop((x0, y0, x0 + tw, y0 + th)).resize((1280, 720), Image.LANCZOS).save(os.path.join(PH, out + '.png'))
        print('photo cards ok')


if __name__ == '__main__':
    main(set(sys.argv[1:]) or None)
