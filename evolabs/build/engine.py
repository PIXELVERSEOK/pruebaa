"""Mini motion-graphics engine: float32 canvas, premultiplied sprites, half-res glow layers,
particles, perspective grid, kinetic typography, bloom/vignette/grain post."""
import os, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

W, H = 1920, 1080
FPS = 60
TR = 0.5  # transition length (s)
BUILD = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.path.join(BUILD, 'fonts')
FONTS = {
    'anton': f'{FONT_DIR}/Anton-Regular.ttf',
    'black': f'{FONT_DIR}/BarlowCondensed-Black.ttf', 'extrabold': f'{FONT_DIR}/BarlowCondensed-ExtraBold.ttf',
    'bold': f'{FONT_DIR}/BarlowCondensed-Bold.ttf', 'semibold': f'{FONT_DIR}/BarlowCondensed-SemiBold.ttf',
    'medium': f'{FONT_DIR}/BarlowCondensed-Medium.ttf', 'regular': f'{FONT_DIR}/BarlowCondensed-Regular.ttf',
    'hud': f'{FONT_DIR}/Rajdhani-SemiBold.ttf', 'hud_bold': f'{FONT_DIR}/Rajdhani-Bold.ttf', 'hud_med': f'{FONT_DIR}/Rajdhani-Medium.ttf',
    'mono': f'{FONT_DIR}/ShareTechMono-Regular.ttf', 'mono_med': f'{FONT_DIR}/ShareTechMono-Regular.ttf', 'mono_bold': f'{FONT_DIR}/ShareTechMono-Regular.ttf',
}
C = {k: np.array(v, np.float32) for k, v in {
    'blue': (0.28, 0.62, 1.00), 'violet': (0.60, 0.40, 1.00), 'cyan': (0.30, 0.92, 1.00),
    'white': (1, 1, 1), 'ice': (0.80, 0.90, 1.00), 'amber': (1.00, 0.74, 0.32),
}.items()}
STATE = {'kick': 1.0, 't': 0.0, 'total': 1.0}


# ----------------------------------------------------------------------------- math
def clamp01(x): return 0.0 if x < 0 else (1.0 if x > 1 else x)
def lerp(a, b, t): return a + (b - a) * t
def smoothstep(e0, e1, x):
    t = clamp01((x - e0) / (e1 - e0)); return t * t * (3 - 2 * t)
def ease_out_cubic(x): x = clamp01(x); return 1 - (1 - x) ** 3
def ease_in_cubic(x): x = clamp01(x); return x ** 3
def ease_in_out_cubic(x):
    x = clamp01(x); return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2
def ease_out_expo(x): x = clamp01(x); return 1.0 if x >= 1 else 1 - 2 ** (-10 * x)
def ease_out_back(x, s=1.70158):
    x = clamp01(x); c3 = s + 1; return 1 + c3 * (x - 1) ** 3 + s * (x - 1) ** 2
def beat(t, period=0.5, phase=0.0, decay=5.0):
    ph = ((t + phase) % period) / period; return math.exp(-ph * decay)


# ----------------------------------------------------------------------------- sprites
class Sprite:
    """Premultiplied RGBA float32 sprite with a small LRU cache of scaled/blurred variants."""
    def __init__(self, rgba_pm):
        self.rgba = np.ascontiguousarray(rgba_pm, dtype=np.float32)
        self.h, self.w = self.rgba.shape[:2]
        self._cache = {}
        self._order = []

    @classmethod
    def load(cls, path):
        a = np.asarray(Image.open(path).convert('RGBA')).astype(np.float32) / 255
        a[..., :3] *= a[..., 3:4]
        return cls(a)

    @classmethod
    def from_alpha(cls, alpha, color):
        col = np.asarray(color, np.float32)
        rgb = col[None, None, :] * alpha[..., None]
        return cls(np.dstack([rgb, alpha]).astype(np.float32))

    def scaled(self, scale, blur=0.0, angle=0.0, max_entries=10):
        key = (round(scale, 3), round(blur * 2) / 2, round(angle * 2) / 2)
        s = self._cache.get(key)
        if s is not None:
            return s
        nw, nh = max(1, int(round(self.w * scale))), max(1, int(round(self.h * scale)))
        pil = Image.fromarray((np.clip(self.rgba, 0, 1) * 255).astype(np.uint8), 'RGBA')
        if (nw, nh) != (self.w, self.h):
            pil = pil.resize((nw, nh), Image.BICUBIC)
        if abs(angle) >= 0.25:
            pil = pil.rotate(angle, resample=Image.BICUBIC, expand=True)
        arr = np.asarray(pil).astype(np.float32) / 255
        if blur > 0.05:
            arr = gaussian_filter(arr, sigma=(blur, blur, 0), mode='nearest')
        s = Sprite(arr)
        if len(self._cache) >= max_entries:
            self._cache.pop(self._order.pop(0), None)
        self._cache[key] = s
        self._order.append(key)
        return s

    def glow(self, sigma, color, ds=4):
        """Soft tinted silhouette. Alpha is downsampled, blurred (padded so the glow is never
        clipped by the sprite bounds) and upsampled again -> cheap and box-free."""
        a = self.rgba[..., 3]
        h, w = a.shape
        hh, ww = max(2, h // ds), max(2, w // ds)
        pad = max(2, int(3 * sigma / ds))
        small = np.asarray(Image.fromarray(np.ascontiguousarray(a), 'F').resize((ww, hh), Image.BOX))
        small = np.pad(small, pad, mode='constant')
        small = gaussian_filter(small, sigma / ds)
        gw, gh = (ww + 2 * pad) * ds, (hh + 2 * pad) * ds
        up = Image.fromarray(np.ascontiguousarray(small), 'F').resize((gw, gh), Image.BILINEAR)
        m = np.asarray(up)
        full = np.zeros((h + 2 * pad * ds, w + 2 * pad * ds), np.float32)
        oy, ox = (full.shape[0] - gh) // 2, (full.shape[1] - gw) // 2
        full[oy:oy + gh, ox:ox + gw] = m
        return Sprite.from_alpha(full, color)

    def flipped_y(self):
        return Sprite(self.rgba[::-1].copy())

    def faded(self, power=1.6):
        yy = np.linspace(0, 1, self.h, dtype=np.float32)[:, None, None]
        f = (1 - yy) ** power
        return Sprite(self.rgba * f)

    def cropped(self, r0, r1):
        return Sprite(self.rgba[r0:r1])


def blit(canvas, spr, cx, cy, alpha=1.0, mode='over', gain=1.0):
    if alpha <= 0.002:
        return
    w, h = spr.w, spr.h
    x0 = int(round(cx)) - (w >> 1); y0 = int(round(cy)) - (h >> 1)
    sx0 = max(0, -x0); sy0 = max(0, -y0)
    ex = min(w, W - x0); ey = min(h, H - y0)
    if ex <= sx0 or ey <= sy0:
        return
    src = spr.rgba[sy0:ey, sx0:ex]
    dst = canvas[y0 + sy0:y0 + ey, x0 + sx0:x0 + ex]
    if mode == 'over':
        a = src[..., 3:4] * alpha
        dst *= (1.0 - a)
        dst += src[..., :3] * alpha
    else:
        dst += src[..., :3] * (alpha * gain)


def light_sweep(canvas, spr, cx, cy, sx, color, strength=0.5, width=70, tilt=0.55):
    """Additive diagonal light band sweeping across a sprite (sx in sprite-local px)."""
    w, h = spr.w, spr.h
    x0 = int(round(cx)) - (w >> 1); y0 = int(round(cy)) - (h >> 1)
    sx0 = max(0, -x0); sy0 = max(0, -y0); ex = min(w, W - x0); ey = min(h, H - y0)
    if ex <= sx0 or ey <= sy0:
        return
    xs = np.arange(sx0, ex, dtype=np.float32)[None, :]
    ys = np.arange(sy0, ey, dtype=np.float32)[:, None]
    band = np.exp(-((xs + tilt * ys - sx) / width) ** 2)
    a = spr.rgba[sy0:ey, sx0:ex, 3]
    canvas[y0 + sy0:y0 + ey, x0 + sx0:x0 + ex] += (a * band)[..., None] * color * strength


# ----------------------------------------------------------------------------- masks / layers
def add_mask(canvas, mask, x, y, color, alpha=1.0, mode='add'):
    h, w = mask.shape
    x = int(round(x)); y = int(round(y))
    sx0 = max(0, -x); sy0 = max(0, -y); ex = min(w, W - x); ey = min(h, H - y)
    if ex <= sx0 or ey <= sy0 or alpha <= 0.001:
        return
    m = mask[sy0:ey, sx0:ex]
    dst = canvas[y + sy0:y + ey, x + sx0:x + ex]
    col = np.asarray(color, np.float32)
    if mode == 'add':
        dst += m[..., None] * col * alpha
    else:
        a = m[..., None] * alpha
        dst *= (1 - a); dst += col * a


class Layer:
    """Half-resolution L-mask drawing layer with bbox tracking, finished as tinted glow+core."""
    def __init__(self):
        self.img = Image.new('L', (W // 2, H // 2), 0)
        self.d = ImageDraw.Draw(self.img)
        self.bb = None

    def _upd(self, xs, ys):
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        if self.bb is None:
            self.bb = [x0, y0, x1, y1]
        else:
            b = self.bb
            b[0] = min(b[0], x0); b[1] = min(b[1], y0); b[2] = max(b[2], x1); b[3] = max(b[3], y1)

    def line(self, pts, w=2, fill=255):
        if len(pts) < 2:
            return
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        self._upd([min(xs) - w, max(xs) + w], [min(ys) - w, max(ys) + w])
        self.d.line([(x * 0.5, y * 0.5) for x, y in pts], fill=fill,
                    width=max(1, int(round(w * 0.5))), joint='curve')

    def circle(self, cx, cy, r, fill=None, outline=None, w=2):
        self._upd([cx - r - w, cx + r + w], [cy - r - w, cy + r + w])
        box = [(cx - r) * 0.5, (cy - r) * 0.5, (cx + r) * 0.5, (cy + r) * 0.5]
        if outline is None:
            self.d.ellipse(box, fill=fill if fill is not None else 255)
        else:
            self.d.ellipse(box, outline=outline, width=max(1, int(round(w * 0.5))))

    def ellipse(self, cx, cy, rx, ry, fill=None, outline=None, w=2):
        self._upd([cx - rx - w, cx + rx + w], [cy - ry - w, cy + ry + w])
        box = [(cx - rx) * 0.5, (cy - ry) * 0.5, (cx + rx) * 0.5, (cy + ry) * 0.5]
        if outline is None:
            self.d.ellipse(box, fill=fill if fill is not None else 255)
        else:
            self.d.ellipse(box, outline=outline, width=max(1, int(round(w * 0.5))))

    def rect(self, x0, y0, x1, y1, fill=None, outline=None, w=2, radius=0):
        self._upd([x0 - w, x1 + w], [y0 - w, y1 + w])
        box = [x0 * 0.5, y0 * 0.5, x1 * 0.5, y1 * 0.5]
        if radius > 0:
            self.d.rounded_rectangle(box, radius=radius * 0.5, fill=fill, outline=outline,
                                     width=max(1, int(round(w * 0.5))))
        elif outline is None:
            self.d.rectangle(box, fill=fill if fill is not None else 255)
        else:
            self.d.rectangle(box, outline=outline, width=max(1, int(round(w * 0.5))))

    def poly(self, pts, fill=255, outline=None, w=2):
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        self._upd(xs, ys)
        self.d.polygon([(x * 0.5, y * 0.5) for x, y in pts], fill=fill, outline=outline)

    def finish(self, canvas, color, alpha=1.0, glow=0.0, glow_gain=1.0, mode='add'):
        if self.bb is None or alpha <= 0.002:
            return
        x0 = max(0, int(self.bb[0]) - 3); y0 = max(0, int(self.bb[1]) - 3)
        x1 = min(W, int(self.bb[2]) + 3); y1 = min(H, int(self.bb[3]) + 3)
        if x1 <= x0 or y1 <= y0:
            return
        hx0, hy0 = x0 // 2, y0 // 2
        hx1, hy1 = min(W // 2, x1 // 2 + 1), min(H // 2, y1 // 2 + 1)
        m = np.asarray(self.img.crop((hx0, hy0, hx1, hy1))).astype(np.float32) / 255
        if glow > 0:
            self._add(canvas, gaussian_filter(m, glow * 0.5), hx0 * 2, hy0 * 2,
                      (hx1 - hx0) * 2, (hy1 - hy0) * 2, color, alpha * glow_gain, mode)
        self._add(canvas, m, hx0 * 2, hy0 * 2, (hx1 - hx0) * 2, (hy1 - hy0) * 2, color, alpha, mode)

    @staticmethod
    def _add(canvas, m, x, y, w, h, color, alpha, mode):
        up = Image.fromarray(np.ascontiguousarray(m), 'F').resize((w, h), Image.BILINEAR)
        mm = np.asarray(up)
        x0 = max(0, x); y0 = max(0, y); x1 = min(W, x + w); y1 = min(H, y + h)
        if x1 <= x0 or y1 <= y0:
            return
        mm = mm[y0 - y:y1 - y, x0 - x:x1 - x]
        dst = canvas[y0:y1, x0:x1]
        col = np.asarray(color, np.float32)
        if mode == 'add':
            dst += mm[..., None] * col * alpha
        else:
            a = mm[..., None] * alpha
            dst *= (1 - a); dst += col * a


# ----------------------------------------------------------------------------- text
_fonts = {}
_text_cache = {}


def font(name, size):
    k = (name, size)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(FONTS[name], size)
    return _fonts[k]


def text_sprite(text, fname='bold', size=48, color=(1, 1, 1), tracking=0.0):
    key = (text, fname, size, tuple(np.round(np.asarray(color, np.float32).ravel(), 3)), round(tracking, 1))
    s = _text_cache.get(key)
    if s is not None:
        return s
    f = font(fname, size)
    asc, desc = f.getmetrics()
    widths = [f.getlength(ch) for ch in text]
    tw = sum(widths) + tracking * max(0, len(text) - 1)
    w = int(tw) + 8; h = asc + desc + 8
    img = Image.new('L', (w, h), 0)
    d = ImageDraw.Draw(img)
    x = 4.0
    for ch, wd in zip(text, widths):
        d.text((x, 4), ch, font=f, fill=255)
        x += wd + tracking
    m = np.asarray(img).astype(np.float32) / 255
    col = np.asarray(color, np.float32)
    rgb = col[None, None, :] * m[..., None]
    s = Sprite(np.dstack([rgb, m]).astype(np.float32))
    if len(_text_cache) > 1500:
        _text_cache.clear()
    _text_cache[key] = s
    return s


def draw_text(canvas, text, x, y, alpha=1.0, fname='bold', size=48, color=(1, 1, 1),
              tracking=0.0, align='left', scale=1.0, blur=0.0, mode='over', gain=1.0):
    """x: left edge (or center/right edge depending on align); y: TOP of the text box."""
    if alpha <= 0.002 or not text:
        return 0, 0
    s = text_sprite(text, fname, size, color, tracking)
    if scale != 1.0 or blur > 0.05:
        s = s.scaled(scale, blur)
    if align == 'center':
        x = x - s.w / 2
    elif align == 'right':
        x = x - s.w
    blit(canvas, s, x + s.w / 2, y + s.h / 2, alpha, mode, gain)
    return s.w, s.h


def kinetic_text(c, text, x, y, t, t0, stagger=0.06, dur=0.6, size=120, fname='extrabold',
                 color=None, tracking=0.0, dy=40, blur=12, align='center', gradient=None,
                 glow=None, glow_gain=0.55, scale_from=1.18):
    """Per-letter reveal. y = vertical CENTER of the text."""
    color = C['white'] if color is None else color
    f = font(fname, size)
    widths = [f.getlength(ch) for ch in text]
    tw = sum(widths) + tracking * (len(text) - 1)
    x0 = x - tw / 2 if align == 'center' else (x - tw if align == 'right' else x)
    n = max(1, len(text) - 1)
    for i, ch in enumerate(text):
        p = clamp01((t - t0 - i * stagger) / dur)
        if p <= 0:
            continue
        e = ease_out_cubic(p); a = e
        col = color if gradient is None else (np.asarray(gradient[0], np.float32) * (1 - i / n)
                                              + np.asarray(gradient[1], np.float32) * (i / n))
        s = text_sprite(ch, fname, size, tuple(np.asarray(col, np.float32).ravel()), 0.0)
        sc = lerp(scale_from, 1.0, e); bl = blur * (1 - e)
        if sc != 1.0 or bl > 0.05:
            s = s.scaled(sc, bl)
        cx = x0 + sum(widths[:i]) + widths[i] / 2 + tracking * i
        cy = y + dy * (1 - e)
        if glow is not None and a > 0.05:
            blit(c, s.glow(14, glow), cx, cy, a * glow_gain, 'add')
        blit(c, s, cx, cy, a)


# ----------------------------------------------------------------------------- particles
class Dust:
    def __init__(self, n=160, seed=5):
        rng = np.random.default_rng(seed)
        self.x = rng.uniform(0, W, n); self.y = rng.uniform(0, H, n)
        self.z = rng.uniform(0.25, 1.0, n)
        self.vx = rng.uniform(-7, 7, n); self.vy = rng.uniform(-14, -3, n)
        self.ph = rng.uniform(0, 6.28, n)
        self.hw, self.hh = W // 2, H // 2

    def render(self, canvas, t, color, alpha=0.4, parallax=(0.0, 0.0)):
        if alpha <= 0.002:
            return
        x = (self.x + self.vx * t + parallax[0] * self.z * 40) % W
        y = (self.y + self.vy * t + parallax[1] * self.z * 40) % H
        br = (0.45 + 0.55 * np.sin(t * 1.7 + self.ph) ** 2) * alpha * self.z
        xs = x * 0.5; ys = y * 0.5
        ix = xs.astype(np.int64); iy = ys.astype(np.int64)
        fx = (xs - ix).astype(np.float32); fy = (ys - iy).astype(np.float32)
        idx = iy * self.hw + ix
        lr = np.zeros(self.hh * self.hw, np.float32)
        for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                            (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            ii = np.clip(idx + dy * self.hw + dx, 0, lr.size - 1)
            lr += np.bincount(ii, weights=br * wgt, minlength=lr.size).astype(np.float32)
        lr = gaussian_filter(lr.reshape(self.hh, self.hw), 1.0)
        up = np.asarray(Image.fromarray(np.ascontiguousarray(lr), 'F').resize((W, H), Image.BILINEAR))
        canvas += up[..., None] * np.asarray(color, np.float32) * 0.9


# ----------------------------------------------------------------------------- background
_bg = None; _vig = None; _grain = []; _beams = None


def _np_smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def bg_base():
    global _bg
    if _bg is None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        nx = (xx - W / 2) / (W / 2); ny = (yy - H * 0.5) / (H / 2)
        r2 = nx * nx * 0.9 + ny * ny * 1.1
        base = np.empty((H, W, 3), np.float32)
        base[...] = (0.010, 0.010, 0.012)
        base += np.exp(-r2 * 1.6)[..., None] * np.array((0.06, 0.055, 0.05), np.float32)
        base += np.exp(-(((nx + 0.95) ** 2) * 1.3 + ((ny - 0.95) ** 2) * 1.3))[..., None] * np.array((0.11, 0.08, 0.03), np.float32)
        base += np.exp(-(((nx - 0.95) ** 2) * 1.3 + ((ny + 0.95) ** 2) * 1.3))[..., None] * np.array((0.02, 0.05, 0.07), np.float32)
        _bg = base
    return _bg


def vignette():
    global _vig
    if _vig is None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        nx = (xx - W / 2) / (W / 2); ny = (yy - H / 2) / (H / 2)
        r = np.sqrt(nx * nx * 0.85 + ny * ny * 0.85)
        _vig = (1.0 - 0.62 * _np_smooth(0.5, 1.4, r))[..., None].astype(np.float32)
    return _vig


def grain_tiles(n=6, amp=0.012, seed=3):
    global _grain
    if not _grain:
        rng = np.random.default_rng(seed)
        _grain = [(rng.standard_normal((H, W, 1)).astype(np.float32) * amp) for _ in range(n)]
    return _grain


def make_beam(w=1100, h=1700, width=150, angle_deg=-30):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2, h / 2
    a = math.radians(angle_deg)
    u = (xx - cx) * math.cos(a) + (yy - cy) * math.sin(a)
    v = -(xx - cx) * math.sin(a) + (yy - cy) * math.cos(a)
    band = np.exp(-(v / width) ** 2)
    fall = np.exp(-(u / (h * 0.5)) ** 2)
    edges = np.clip((w / 2 - np.abs(xx - cx)) / 140, 0, 1) * np.clip((h / 2 - np.abs(yy - cy)) / 140, 0, 1)
    return (band * fall * edges).astype(np.float32)


def beams():
    global _beams
    if _beams is None:
        _beams = (make_beam(1100, 1700, 150, -30), make_beam(1300, 1800, 220, 32))
    return _beams


def draw_grid(canvas, t, alpha=0.1, color=None, horizon=0.60, pan=(0.0, 0.0), speed=0.9):
    if alpha <= 0.002:
        return
    hw, hh = W // 2, H // 2
    img = Image.new('L', (hw, hh), 0)
    d = ImageDraw.Draw(img)
    yh = int(hh * horizon); cx = hw / 2 + pan[0] * 0.25
    K = hh - yh
    off = (t * speed) % 1.0
    for k in range(1, 30):
        z = k - off
        y = yh + K / z
        b = int(255 * alpha * min(1.0, 1.6 / z))
        if b <= 2:
            continue
        d.line([(0, y), (hw, y)], fill=b, width=1)
    for i in range(-18, 19):
        xb = cx + i * hw / 9
        d.line([(cx, yh), (xb, hh)], fill=int(255 * alpha * 0.55), width=1)
    m = np.asarray(img).astype(np.float32) / 255
    m = gaussian_filter(m, 0.7)
    up = np.asarray(Image.fromarray(np.ascontiguousarray(m), 'F').resize((W, H), Image.BILINEAR))
    canvas += up[..., None] * np.asarray(color if color is not None else C['gold_lo'], np.float32)


def post(canvas, frame, bloom=0.55, bloom_thr=0.60, grain_amt=1.0):
    bright = canvas - bloom_thr
    np.maximum(bright, 0.0, out=bright)
    lr = bright.reshape(H // 4, 4, W // 4, 4, 3).mean(axis=(1, 3))
    for ch in range(3):
        lr[..., ch] = gaussian_filter(lr[..., ch], 4.0)
        up = Image.fromarray(np.ascontiguousarray(lr[..., ch]), 'F').resize((W, H), Image.BILINEAR)
        canvas[..., ch] += np.asarray(up) * bloom
    canvas *= vignette()
    g = grain_tiles()
    canvas += g[frame % len(g)] * grain_amt
    np.clip(canvas, 0, 1, out=canvas)
    return canvas
