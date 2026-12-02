"""Frame renderer for the 45 s 'layered software architecture' explainer.
Isometric glass 3D (software rasteriser) + neon HUD: dashed data lines with travelling pulses,
glassmorphism tags, blueprint floor grid, volumetric shafts, bloom. One continuous camera move."""
import os, sys, json, math
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'build'))
import engine, e3d
from engine import Layer, blit, draw_text, text_sprite, kinetic_text, clamp01, lerp, ease_out_cubic, ease_in_out_cubic, ease_out_back, font

W, H, FPS = engine.W, engine.H, engine.FPS
TL = json.load(open(os.path.join(HERE, 'timeline.json')))
EV = TL['events']; SCENES = TL['scenes']; TOTAL = TL['total']
SS = 2                                     # 3D supersampling factor

BLUE = (0.28, 0.62, 1.00); VIOLET = (0.60, 0.40, 1.00); CYAN = (0.30, 0.92, 1.00); WHITE = (0.93, 0.96, 1.00)
LCOL = {'app': BLUE, 'logic': VIOLET, 'data': CYAN}
FLOOR_Y = -2.8
LAYERS = [('data', 0.0, 'L3', 'DATA', 'PERSISTENCE'), ('logic', 1.4, 'L2', 'BUSINESS LOGIC', 'RULES · SERVICES'), ('app', 2.8, 'L1', 'APPLICATION', 'UI · USER-FACING')]
# key, x, y (floating at its layer level), title, sub, icon, colour, tag side
MODULES = [('M3', -6.8, 2.8, 'API GATEWAY', 'ROUTING · RATE LIMIT', 'gateway', CYAN, 'top'),
           ('M1', -9.9, 2.1, 'AUTH', 'IDENTITY · TOKENS', 'shield', VIOLET, 'bottom'),
           ('M2', -13.0, 1.4, 'NOTIFICATIONS', 'EMAIL · PUSH', 'bell', BLUE, 'top')]
DBS = [('sql', -1.8, 'SQL', 'RELATIONAL', BLUE, 'left'), ('nosql', 0.2, 'NoSQL', 'DOCUMENTS', CYAN, 'bottom')]
CLOUD = ('cloud', 2.4, 'CLOUD STORAGE', 'OBJECTS · FILES', VIOLET)
MZ = 1.0                                    # modules row z
TRUNK_X = -3.6                              # vertical service bus between modules and layers
DZ, DY = 3.0, -1.6                          # databases row


# ----------------------------------------------------------------------------- camera
KEYS = [(0.0, (0, 2.6, 0), 45, 30, 168), (6.2, (0, 3.2, 0), 45, 30, 168), (8.4, (0, 2.4, 0), 46, 29, 118),
        (17.0, (0, 2.4, 0), 53, 27, 118), (19.2, (-2.0, 2.0, 0.4), 55, 27, 98), (29.6, (-2.0, 2.0, 0.4), 58, 27, 98),
        (31.6, (-0.2, 0.2, 1.1), 56, 32, 78), (39.6, (-0.2, 0.2, 1.1), 55, 32, 78), (43.2, (-2.6, -0.2, 1.0), 50, 30, 58), (45.0, (-2.6, -0.2, 1.0), 49.5, 30, 56)]


def cam_at(t):
    for (ta, pa, aa, ea, za), (tb, pb, ab, eb, zb) in zip(KEYS, KEYS[1:]):
        if ta <= t <= tb:
            u = ease_in_out_cubic((t - ta) / (tb - ta))
            return e3d.Camera(tuple(lerp(np.array(pa, np.float32), np.array(pb, np.float32), u)), lerp(aa, ab, u), lerp(ea, eb, u), lerp(za, zb, u), W, H)
    k = KEYS[-1]; return e3d.Camera(k[1], k[2], k[3], k[4], W, H)


# ----------------------------------------------------------------------------- static assets
_bg = None; _shafts = None; _dot = {}; _panel_masks = {}


def bg():
    global _bg
    if _bg is None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        nx = (xx - W / 2) / (W / 2); ny = (yy - H / 2) / (H / 2)
        b = np.empty((H, W, 3), np.float32); b[...] = (0.012, 0.018, 0.042)
        b += np.exp(-(nx * nx * 1.1 + ny * ny * 1.4) * 1.4)[..., None] * np.array((0.03, 0.06, 0.16), np.float32)
        b += np.exp(-(((nx + 0.9) ** 2) * 1.2 + ((ny + 0.5) ** 2) * 1.6))[..., None] * np.array((0.10, 0.04, 0.20), np.float32)
        b += np.exp(-(((nx - 1.0) ** 2) * 1.2 + ((ny - 0.9) ** 2) * 1.6))[..., None] * np.array((0.02, 0.07, 0.16), np.float32)
        # faint screen-space dot grid
        dots = ((xx % 48 == 0) & (yy % 48 == 0)).astype(np.float32)
        dots = gaussian_filter(dots, 1.2)
        b += dots[..., None] * np.array((0.10, 0.14, 0.22), np.float32)
        _bg = b
    return _bg


def shafts():
    """Two soft volumetric light shafts falling from above (screen space masks)."""
    global _shafts
    if _shafts is None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        out = []
        for cx, slope, w0, k in ((W * 0.46, 60, 90, 0.55), (W * 0.60, -90, 140, 0.5)):
            cx_y = cx + slope * (yy / H)
            wd = w0 + k * yy
            m = np.exp(-((xx - cx_y) / wd) ** 2) * np.exp(-(yy / (H * 0.95)) ** 1.5) * np.clip(1 - yy / H, 0, 1) ** 0.3
            out.append(m.astype(np.float32))
        _shafts = out
    return _shafts


def glow_dot(canvas, x, y, r, color, alpha=1.0, core=0.35):
    """Soft radial glow + bright core, cached per radius."""
    x = int(round(x)); y = int(round(y)); r = int(max(2, round(r)))
    key = r
    sp = _dot.get(key)
    if sp is None:
        n = 2 * r * 3 + 1
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        d = np.sqrt((xx - n / 2) ** 2 + (yy - n / 2) ** 2) / r
        a = np.exp(-d * d * 1.6) * 0.75 + np.exp(-d * d * 14) * core
        a[d > 3] = 0
        sp = engine.Sprite.from_alpha(a.astype(np.float32), color); _dot[key] = sp
    if color != tuple(np.round(sp.rgba[sp.h // 2, sp.w // 2, :3] / (sp.rgba[sp.h // 2, sp.w // 2, 3] + 1e-6), 3)):
        sp = engine.Sprite.from_alpha(sp.rgba[..., 3], color)
    blit(canvas, sp, x, y, alpha, 'add')


def panel_mask(w, h, r):
    key = (w, h, r)
    m = _panel_masks.get(key)
    if m is None:
        img = Image.new('L', (w + 2 * 24, h + 2 * 24), 0); d = ImageDraw.Draw(img)
        d.rounded_rectangle((24, 24, 24 + w, 24 + h), radius=r, fill=255)
        m = np.asarray(img).astype(np.float32) / 255
        bord = Image.new('L', (w + 2 * 24, h + 2 * 24), 0); d = ImageDraw.Draw(bord)
        d.rounded_rectangle((24, 24, 24 + w, 24 + h), radius=r, outline=255, width=2)
        ba = np.asarray(bord).astype(np.float32) / 255
        _panel_masks[key] = (m, ba, gaussian_filter(ba, 5))
        m = _panel_masks[key]
    return m


def glass(canvas, x, y, w, h, color, alpha=1.0, r=12, fill_a=0.22):
    """Glassmorphism panel: backdrop blur + tinted translucent fill + glowing 2 px border."""
    x, y, w, h = int(x), int(y), int(w), int(h)
    m, bord, glow = panel_mask(w, h, r)
    ph, pw = m.shape
    x0, y0 = x - 24, y - 24
    sx0, sy0 = max(0, -x0), max(0, -y0); ex, ey = min(pw, W - x0), min(ph, H - y0)
    if ex <= sx0 or ey <= sy0:
        return
    mm = m[sy0:ey, sx0:ex][..., None]
    reg = canvas[y0 + sy0:y0 + ey, x0 + sx0:x0 + ex]
    small = np.asarray(Image.fromarray((np.clip(reg, 0, 1) * 255).astype(np.uint8)).resize((max(1, (ex - sx0) // 4), max(1, (ey - sy0) // 4)), Image.BOX)).astype(np.float32) / 255
    small = gaussian_filter(small, (1.8, 1.8, 0))
    up = np.asarray(Image.fromarray((small * 255).astype(np.uint8)).resize((ex - sx0, ey - sy0), Image.BILINEAR)).astype(np.float32) / 255
    k = mm * (0.85 * alpha)
    reg *= (1 - k); reg += up * k
    fa = mm * (fill_a * alpha)
    reg *= (1 - fa); reg += np.array(color, np.float32) * fa
    col = np.array(color, np.float32)
    reg += bord[sy0:ey, sx0:ex][..., None] * col * (0.85 * alpha)
    reg += glow[sy0:ey, sx0:ex][..., None] * col * (0.35 * alpha)


def tag(canvas, ax, ay, title, sub, color, alpha=1.0, side='right', leader=True):
    """Glass label tag anchored to a 3D point (ax, ay in screen px)."""
    if alpha <= 0.01:
        return
    f1 = font('hud_bold', 24); f2 = font('mono', 15)
    tw = max(f1.getlength(title), f2.getlength(sub) + 22)
    w, h = int(tw) + 52, 60
    if side == 'right':
        x, y = ax + 44, ay - h / 2
    elif side == 'left':
        x, y = ax - 44 - w, ay - h / 2
    elif side == 'bottom':
        x, y = ax - w / 2, ay + 34
    else:
        x, y = ax - w / 2, ay - h - 34
    glass(canvas, x, y, w, h, color, alpha, r=12)
    L = Layer()
    if leader:
        if side == 'right':
            L.line([(ax, ay), (x, ay)], w=1.5, fill=int(200 * alpha))
        elif side == 'left':
            L.line([(ax, ay), (x + w, ay)], w=1.5, fill=int(200 * alpha))
        elif side == 'bottom':
            L.line([(ax, ay), (ax, y)], w=1.5, fill=int(200 * alpha))
        else:
            L.line([(ax, ay), (ax, y + h)], w=1.5, fill=int(200 * alpha))
    L.circle(ax, ay, 4, fill=int(255 * alpha))
    L.circle(x + 22, y + h / 2, 5, fill=int(255 * alpha))
    L.finish(canvas, color, 1.0, glow=2.5, glow_gain=0.8)
    draw_text(canvas, title, x + 38, y + 9, alpha, 'hud_bold', 24, WHITE, tracking=1.0)
    draw_text(canvas, sub, x + 38, y + 37, alpha * 0.75, 'mono', 14, color, tracking=0.5)


def icon(L, kind, cx, cy, s=1.0, fill=255):
    """Minimalist line icons drawn on a half-res Layer (stroke only)."""
    def P(pts): return [(cx + x * s, cy + y * s) for x, y in pts]
    w = max(1, int(round(2.4 * s)))
    if kind == 'shield':
        L.line(P([(0, -20), (16, -13), (14, 4), (0, 20), (-14, 4), (-16, -13), (0, -20)]), w=w, fill=fill)
        L.line(P([(-7, 0), (-2, 6), (9, -7)]), w=w, fill=fill)
    elif kind == 'bell':
        L.line(P([(-15, 11), (-12, 8), (-10, -3), (-6, -12), (0, -16), (6, -12), (10, -3), (12, 8), (15, 11), (-15, 11)]), w=w, fill=fill)
        L.circle(cx, cy + 16 * s, 4 * s, fill=fill)
        L.line(P([(0, -22), (0, -16)]), w=w, fill=fill)
    elif kind == 'gateway':
        hexa = [(4 + 13 * math.cos(a), 13 * math.sin(a)) for a in np.linspace(0, 2 * np.pi, 7)[:-1]]
        L.line(P(hexa + [hexa[0]]), w=w, fill=fill)
        for yy in (-12, 0, 12):
            L.line(P([(-28, yy), (-10, yy * 0.3)]), w=w, fill=fill)
        L.line(P([(17, 0), (30, 0)]), w=w, fill=fill)
        L.line(P([(25, -5), (30, 0), (25, 5)]), w=w, fill=fill)
    elif kind == 'cloud':
        for (ox, oy, r) in ((-12, 6, 10), (0, -2, 13), (13, 6, 10), (0, 10, 10)):
            L.circle(cx + ox * s, cy + oy * s, r * s, fill=fill)
        for (ox, oy, r) in ((-12, 7, 6), (0, 0, 9), (13, 7, 6), (0, 12, 6)):
            L.circle(cx + ox * s, cy + oy * s, r * s, fill=0)
        L.line(P([(-14, 10), (14, 10)]), w=w, fill=0)


# ----------------------------------------------------------------------------- 3D paths
class Path:
    def __init__(self, pts, color, t0, draw_dur=0.8, period=0.9, speed=4.0, phase=0.0, dash_col=None):
        self.pts = [np.array(p, np.float32) for p in pts]
        self.color = color; self.t0 = t0; self.draw_dur = draw_dur; self.period = period; self.speed = speed; self.phase = phase
        seg = [np.linalg.norm(b - a) for a, b in zip(self.pts, self.pts[1:])]
        self.cum = np.concatenate([[0], np.cumsum(seg)]); self.length = self.cum[-1]

    def point_at(self, s):
        s = float(np.clip(s, 0, self.length))
        k = int(np.searchsorted(self.cum, s, side='right') - 1); k = min(k, len(self.pts) - 2)
        a, b = self.pts[k], self.pts[k + 1]
        u = 0 if self.cum[k + 1] == self.cum[k] else (s - self.cum[k]) / (self.cum[k + 1] - self.cum[k])
        return a + (b - a) * u

    def clipped(self, s_max):
        out = [self.pts[0]]
        for k in range(len(self.pts) - 1):
            if self.cum[k + 1] <= s_max:
                out.append(self.pts[k + 1])
            else:
                u = (s_max - self.cum[k]) / max(1e-6, self.cum[k + 1] - self.cum[k])
                out.append(self.pts[k] + (self.pts[k + 1] - self.pts[k]) * u); break
        return out


def draw_path(canvas, cam, path, t, alpha=1.0, width=1.6):
    if t < path.t0 or alpha <= 0.01:
        return
    p = ease_out_cubic(clamp01((t - path.t0) / path.draw_dur))
    s_max = p * path.length
    pts3 = path.clipped(s_max)
    sx, sy, _ = cam.project(np.array(pts3)).T
    pts = list(zip(sx, sy))
    L = Layer()
    # dashed neon line marching toward the destination
    dash, gap = 14, 10; off = (t * 26) % (dash + gap)
    acc = -off
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        seg = math.hypot(x1 - x0, y1 - y0); pos = 0.0
        while pos < seg:
            a = max(0, -acc); b = min(seg - pos, dash - acc)
            if b > a:
                u0, u1 = (pos + a) / seg, (pos + b) / seg
                L.line([(x0 + (x1 - x0) * u0, y0 + (y1 - y0) * u0), (x0 + (x1 - x0) * u1, y0 + (y1 - y0) * u1)], w=width, fill=int(230 * alpha))
            acc += (seg - pos) if acc + dash < 0 else 0
            step = (dash - acc) if acc < 0 else (dash + gap - acc)
            pos += step; acc += step
            if acc >= dash + gap:
                acc -= dash + gap
    L.finish(canvas, path.color, 1.0, glow=2.2, glow_gain=0.9)
    # draw-on head
    if p < 1.0:
        glow_dot(canvas, sx[-1], sy[-1], 7, path.color, alpha)
    # travelling pulses
    tp = t - (path.t0 + path.draw_dur)
    if tp > 0:
        n = int(path.length / path.speed / path.period) + 2
        for k in range(n):
            s = ((tp + k * path.period + path.phase) * path.speed) % (path.length + 1.2)
            if s > path.length:
                continue
            fade = clamp01(s / 0.6) * clamp01((path.length - s) / 0.6 + 0.2)
            for j, (dk, fa) in enumerate(((0, 1.0), (0.42, 0.55), (0.84, 0.25))):
                q = path.point_at(s - dk)
                px, py, _ = cam.project(q)[0]
                glow_dot(canvas, px, py, 7 if j == 0 else 4, WHITE if j == 0 else path.color, alpha * fa * fade * 0.95)


# ----------------------------------------------------------------------------- scene graph
def layer_state(t, t0):
    p = ease_out_cubic(clamp01((t - t0) / 0.9)); a = clamp01((t - t0) / 0.45)
    return -1.1 * (1 - p), a


def build(t, cam):
    """Returns (meshes, info) where info holds projected anchors and per-object alphas."""
    meshes = []; info = {'layers': {}, 'modules': {}, 'dbs': {}, 'cube': None}
    # --- cube lattice (glass shell) ---
    cr = EV['cube_rise']; pc = ease_out_cubic(clamp01((t - cr) / 2.3)); ac = clamp01((t - cr) / 0.7)
    cube_y = lerp(-0.6, 4.7, pc)
    if ac > 0:
        meshes.append(e3d.box(1.6, 1.6, 1.6, BLUE, center=(0, cube_y, 0), alpha=0.09 * ac, rim=1.2, spec=1.0))
        meshes.append(e3d.box(1.1, 1.1, 1.1, VIOLET, center=(0, cube_y, 0), alpha=0.06 * ac, rim=1.2))
    info['cube'] = (cube_y, ac, pc)
    # --- glass layers ---
    for key, y, ev, title, sub in LAYERS:
        dy, a = layer_state(t, EV[ev])
        if a <= 0:
            continue
        col = LCOL[key]
        meshes.append(e3d.rounded_slab(5, 5, 0.35, 0.45, col, center=(0, y + dy, 0), alpha=0.36 * a, rim=0.9, seg=5))
        meshes.append(e3d.rounded_slab(3.3, 3.3, 0.14, 0.3, col, center=(0, y + dy, 0), alpha=0.26 * a, emissive=0.16, seg=4))
        info['layers'][key] = (y + dy, a)
    # --- service modules sliding in from the left ---
    for key, x, y, title, sub, ic, col, side in MODULES:
        t0 = EV[key]; p = ease_out_cubic(clamp01((t - t0) / 1.0)); a = clamp01((t - t0) / 0.4)
        if a <= 0:
            continue
        mx = x - 7.5 * (1 - p)
        meshes.append(e3d.rounded_slab(1.7, 1.3, 1.0, 0.22, col, center=(mx, y, MZ), alpha=0.32 * a, rim=1.0, seg=4))
        meshes.append(e3d.box(0.9, 0.5, 0.6, col, center=(mx, y, MZ), alpha=0.55 * a, emissive=0.4))
        info['modules'][key] = (mx, y, a, title, sub, ic, col, side)
    # --- databases + cloud ---
    for key, x, title, sub, col, side in DBS:
        t0 = EV[key]; s = ease_out_back(clamp01((t - t0) / 0.8)); a = clamp01((t - t0) / 0.4)
        if a <= 0:
            continue
        for k in range(3):
            meshes.append(e3d.cylinder(0.62 * s, 0.2 * s, col, center=(x, DY + k * 0.42 * s, DZ), seg=24, alpha=0.5 * a, spec=0.9))
            meshes.append(e3d.ring(0.62 * s, 0.70 * s, CYAN if col == BLUE else BLUE, center=(x, DY + (k * 0.42 + 0.1) * s, DZ), seg=28, emissive=0.9 * a))
        info['dbs'][key] = (x, a, s, title, sub, col, side)
    t0 = EV['cloud']; s = ease_out_back(clamp01((t - t0) / 0.8)); a = clamp01((t - t0) / 0.4)
    if a > 0:
        meshes.append(e3d.ring(0.5 * s, 0.62 * s, VIOLET, center=(CLOUD[1], DY - 0.55, DZ), seg=28, emissive=0.9 * a))
        info['cloud'] = (a, s)
    return meshes, info


def paths():
    """Connection routes (world space)."""
    Lx = -2.5   # left edge of the slabs
    out = []
    # modules -> layers (scene 3)
    out.append(Path([(TRUNK_X, 0.0, MZ), (TRUNK_X, 2.8, MZ)], CYAN, EV['connect'] - 0.2, draw_dur=0.6, speed=3.0))
    for i, yy in enumerate((0.0, 1.4, 2.8)):
        out.append(Path([(TRUNK_X, yy, MZ), (Lx, yy, MZ)], CYAN, EV['connect'] + 0.15 + 0.15 * i, draw_dur=0.4, phase=0.3 * i, speed=3.0))
    out.append(Path([(-6.8, 2.8, MZ), (TRUNK_X, 2.8, MZ)], CYAN, EV['connect'] + 0.0, phase=0.0))
    out.append(Path([(-9.9, 2.1, MZ), (TRUNK_X, 2.1, MZ)], VIOLET, EV['connect'] + 0.35, phase=0.3))
    out.append(Path([(-13.0, 1.4, MZ), (TRUNK_X, 1.4, MZ)], BLUE, EV['connect'] + 0.7, phase=0.6))
    # databases -> data layer (scene 4)
    for i, (key, x, _, _, col, _side) in enumerate(DBS):
        out.append(Path([(x, DY + 0.9, DZ), (x, 0.0, DZ), (x, 0.0, 2.5)], col, EV['db_connect'] + 0.3 * i, phase=0.2 * i))
    out.append(Path([(CLOUD[1], DY - 0.4, DZ), (CLOUD[1], 0.0, DZ), (CLOUD[1], 0.0, 2.5)], VIOLET, EV['db_connect'] + 0.6, phase=0.5))
    # vertical backbone between layers (scene 5)
    for i, (x, z) in enumerate(((1.6, 1.6), (-1.6, -1.6))):
        out.append(Path([(x, 0.2, z), (x, 3.0, z), (x, 4.0, z)], CYAN if i == 0 else VIOLET, EV['pullback'] + 0.4 + 0.3 * i, phase=0.4 * i, speed=3.2))
    return out


PATHS = None


# ----------------------------------------------------------------------------- overlays
def draw_floor(canvas, cam, t, alpha=1.0):
    L = Layer()
    tx, tz = cam.target[0], cam.target[2]
    N = 28
    for i in range(-N, N + 1):
        d = abs(i - tz); b = math.exp(-(d / 12.0) ** 2) * (1.0 if i % 4 == 0 else 0.45)
        if b < 0.03:
            continue
        sx, sy, _ = cam.project([(-N, FLOOR_Y, i), (N, FLOOR_Y, i)]).T
        L.line(list(zip(sx, sy)), w=1.2 if i % 4 else 1.6, fill=int(255 * b * alpha))
    for i in range(-N, N + 1):
        d = abs(i - tx); b = math.exp(-(d / 12.0) ** 2) * (1.0 if i % 4 == 0 else 0.45)
        if b < 0.03:
            continue
        sx, sy, _ = cam.project([(i, FLOOR_Y, -N), (i, FLOOR_Y, N)]).T
        L.line(list(zip(sx, sy)), w=1.2 if i % 4 else 1.6, fill=int(255 * b * alpha))
    L.finish(canvas, (0.30, 0.55, 1.0), 0.22, glow=1.4, glow_gain=0.7)
    # expanding scan ring on the floor
    r = ((t % 8.0) / 8.0) * 20 + 1
    cx, cy, _ = cam.project([(tx, FLOOR_Y, tz)])[0]
    L2 = Layer(); L2.ellipse(cx, cy, r * cam.zoom, r * cam.zoom * math.sin(math.radians(30)) * 1.0, outline=int(255 * (1 - r / 21) * alpha), w=2)
    L2.finish(canvas, CYAN, 0.35, glow=3.0, glow_gain=1.0)


def draw_cube(canvas, cam, t, info):
    cube_y, ac, pc = info; cube_t0 = EV['cube_rise']
    if ac <= 0:
        return
    s = 0.8
    nodes = [(x, y, z) for x in (-s, 0, s) for y in (-s, 0, s) for z in (-s, 0, s)]
    nodes = [(x, y + cube_y, z) for x, y, z in nodes]
    sx, sy, sz = cam.project(np.array(nodes)).T
    idx = {n: i for i, n in enumerate(nodes)}
    edges = []
    for i, (x, y, z) in enumerate(nodes):
        for dx, dy, dz in ((s, 0, 0), (0, s, 0), (0, 0, s)):
            j = idx.get((x + dx, y + dy, z + dz))
            if j is not None:
                edges.append((i, j))
    L = Layer()
    for i, j in edges:
        L.line([(sx[i], sy[i]), (sx[j], sy[j])], w=1.4, fill=int(200 * ac))
    L.finish(canvas, (0.45, 0.70, 1.0), 0.75, glow=2.4, glow_gain=0.9)
    # pulses along random edges
    if pc > 0.5:
        for k in range(7):
            e = edges[(k * 7 + 3) % len(edges)]
            u = ((t * 1.3 + k * 0.37) % 1.0)
            px = sx[e[0]] + (sx[e[1]] - sx[e[0]]) * u; py = sy[e[0]] + (sy[e[1]] - sy[e[0]]) * u
            glow_dot(canvas, px, py, 5, WHITE, ac * 0.9)
    # nodes
    for i, (x, y, z) in enumerate(nodes):
        na = clamp01((t - cube_t0 - 0.25 - 0.045 * i) / 0.4)
        if na <= 0:
            continue
        depth = (sz[i] - sz.min()) / (sz.max() - sz.min() + 1e-6)
        corner = abs(x) + abs(y - cube_y) + abs(z) > 2.3
        r = 6 if corner else 4.5
        pul = 0.75 + 0.25 * math.sin(t * 3 + i)
        glow_dot(canvas, sx[i], sy[i], r, VIOLET if corner else CYAN, ac * na * (0.55 + 0.45 * depth) * pul)
    # outer glow halo
    cx, cy, _ = cam.project([(0, cube_y, 0)])[0]
    glow_dot(canvas, cx, cy, 120, (0.35, 0.45, 1.0), 0.18 * ac * (0.8 + 0.2 * math.sin(t * 1.5)))


def draw_slab_edges(canvas, cam, t, info):
    for key, (y, a) in info['layers'].items():
        col = LCOL[key]; s = 2.5
        pts = e3d.rounded_rect_outline(5, 5, 0.45, 5)
        P = [(x, y + 0.175, z) for x, z in pts] + [(pts[0][0], y + 0.175, pts[0][1])]
        sx, sy, _ = cam.project(np.array(P)).T
        L = Layer(); L.line(list(zip(sx, sy)), w=1.8, fill=int(255 * a))
        L.finish(canvas, col, 0.9, glow=2.6, glow_gain=1.0)
        # small corner accent marks (blueprint feel)
        ax, ay, _ = cam.project([(s, y + 0.175, -s)])[0]
        glow_dot(canvas, ax, ay, 4, WHITE, 0.8 * a)


def render_frame(t, frame):
    cam = cam_at(t)
    canvas = bg().copy()
    # volumetric shafts
    for k, m in enumerate(shafts()):
        canvas += m[..., None] * np.array((0.10, 0.16, 0.34) if k == 0 else (0.18, 0.12, 0.36), np.float32) * (0.55 + 0.25 * math.sin(t * 0.7 + k))
    draw_floor(canvas, cam, t)
    meshes, info = build(t, cam)
    if meshes:
        rgba = e3d.render(meshes, cam, W, H, ss=SS, rim_color=(0.45, 0.75, 1.0))
        e3d.blit_rgba(canvas, rgba)
    draw_slab_edges(canvas, cam, t, info)
    draw_cube(canvas, cam, t, info['cube'])
    global PATHS
    if PATHS is None:
        PATHS = paths()
    surge = 1.0 + 0.35 * math.exp(-((t - EV['surge']) / 0.6) ** 2) + (0.25 if t > EV['pullback'] else 0.0)
    for p in PATHS:
        draw_path(canvas, cam, p, t, alpha=min(1.0, surge))
    # --- labels ---
    if t >= EV['label_app'] and info['cube'][1] > 0:
        cx, cy, _ = cam.project([(0, info['cube'][0], 0)])[0]
        a = clamp01((t - EV['label_app']) / 0.5) * (1 - clamp01((t - (EV['L1'] - 0.6)) / 0.5))
        if a > 0.01:
            if t < EV['label_app'] + 0.9:
                kinetic_text(canvas, 'Application', cx, cy + 215, t, EV['label_app'], stagger=0.035, dur=0.55, size=88, fname='black', color=WHITE, glow=BLUE, glow_gain=0.6)
            else:
                draw_text(canvas, 'Application', cx, cy + 215 - 44, a, 'black', 88, WHITE, align='center')
    for key, y, ev, title, sub in LAYERS:
        if key not in info['layers']:
            continue
        yy, a = info['layers'][key]
        la = clamp01((t - EV[ev] - 0.45) / 0.5)
        ax, ay, _ = cam.project([(2.5, yy, -2.5)])[0]
        tag(canvas, ax, ay, title, sub, LCOL[key], la, 'right')
    for key, (mx, my, a, title, sub, ic, col, side) in info['modules'].items():
        t0 = EV[key]
        ax, ay, _ = cam.project([(mx, my + 0.5, MZ)])[0]
        la = clamp01((t - t0 - 0.55) / 0.45)
        if side == 'bottom':
            bx, by, _ = cam.project([(mx, my - 0.5, MZ)])[0]
            tag(canvas, bx, by, title, sub, col, la, 'bottom', leader=True)
        else:
            tag(canvas, ax, ay, title, sub, col, la, 'top', leader=True)
        L = Layer(); icon(L, ic, ax, ay - 4, 0.62, fill=int(255 * a)); L.finish(canvas, WHITE, 0.95, glow=2.0, glow_gain=0.8)
        if t - t0 < 0.7:
            glow_dot(canvas, ax, ay, 90, col, 0.5 * (1 - (t - t0) / 0.7))
    for key, (x, a, s, title, sub, col, side) in info['dbs'].items():
        if side == 'bottom':
            ax, ay, _ = cam.project([(x, DY - 0.05, DZ)])[0]
        else:
            ax, ay, _ = cam.project([(x, DY + 0.9, DZ)])[0]
        la = clamp01((t - EV[key] - 0.5) / 0.45)
        tag(canvas, ax, ay, title, sub, col, la, side)
        if t - EV[key] < 0.7:
            glow_dot(canvas, ax, ay, 90, col, 0.5 * (1 - (t - EV[key]) / 0.7))
    if 'cloud' in info:
        a, s = info['cloud']
        ax, ay, _ = cam.project([(CLOUD[1], DY - 0.9 + 0.08 * math.sin(t * 1.6), DZ)])[0]
        L = Layer(); icon(L, 'cloud', ax, ay, 1.25 * s, fill=int(255 * a)); L.finish(canvas, WHITE, 0.95, glow=2.4, glow_gain=0.8)
        tag(canvas, ax, ay, CLOUD[2], CLOUD[3], CLOUD[4], clamp01((t - EV['cloud'] - 0.5) / 0.45), 'left', leader=True)
        if t - EV['cloud'] < 0.7:
            glow_dot(canvas, ax, ay, 90, CLOUD[4], 0.5 * (1 - (t - EV['cloud']) / 0.7))
    # --- final kinetic text ---
    words = ['Scalable.', 'Secure.', 'Modular.']
    f = font('black', 100); gap = 46
    widths = [f.getlength(w) for w in words]; total = sum(widths) + gap * 2
    x = W / 2 - total / 2
    for i, (w, wd) in enumerate(zip(words, widths)):
        t0 = EV[f'text{i + 1}']
        if t >= t0:
            kinetic_text(canvas, w, x, 935, t, t0, stagger=0.03, dur=0.5, size=100, fname='black', color=WHITE,
                         glow=BLUE if i != 1 else VIOLET, glow_gain=0.55, dy=26, scale_from=1.1)
        x += wd + gap
    # --- atmosphere ---
    dust.render(canvas, t, (0.55, 0.75, 1.0), 0.22)
    canvas = engine.post(canvas, frame, bloom=0.62, bloom_thr=0.52, grain_amt=0.6)
    draw_hud(canvas, t)
    # fades
    fade = clamp01(t / 0.6) * (1 - clamp01((t - (TOTAL - 0.7)) / 0.7))
    canvas *= fade
    return canvas


SCENE_NAMES = ['01 · STRUCTURE', '02 · LAYERS', '03 · SERVICES', '04 · DATA', '05 · SYSTEM']
dust = engine.Dust(140, seed=11)


def draw_hud(canvas, t):
    a = clamp01((t - 0.4) / 0.6)
    L = Layer()
    blink = 0.5 + 0.5 * (math.sin(t * 4) > 0)
    L.circle(50, 64, 5, fill=int(255 * a * blink))
    L.finish(canvas, CYAN, 1.0, glow=3.0)
    draw_text(canvas, 'LAYERED ARCHITECTURE', 70, 52, a * 0.85, 'mono', 20, WHITE, tracking=3.0)
    draw_text(canvas, 'SOFTWARE DESIGN · EXPLAINER', 70, 78, a * 0.45, 'mono', 14, CYAN, tracking=2.0)
    # scene progress segments
    for i, (s0, s1) in enumerate(SCENES):
        p = clamp01((t - s0) / (s1 - s0))
        x = 64 + i * 84; y = 1034
        L2 = Layer(); L2.rect(x, y, x + 72, y + 4, fill=int(70 * a)); L2.finish(canvas, (0.5, 0.6, 0.8), 1.0)
        if p > 0:
            L3 = Layer(); L3.rect(x, y, x + 72 * p, y + 4, fill=int(255 * a)); L3.finish(canvas, CYAN, 1.0, glow=2.0, glow_gain=0.8)
    cur = max(i for i, (s0, s1) in enumerate(SCENES) if t >= s0)
    draw_text(canvas, SCENE_NAMES[cur], 64 + 5 * 84 + 6, 1022, a * 0.6, 'mono', 16, WHITE, tracking=1.5)


if __name__ == '__main__':
    import time
    for tt in (1.2, 4.5, 16.9, 23.0, 34.5, 42.0):
        t0 = time.time(); img = render_frame(tt, int(tt * FPS)); print(tt, f'{time.time() - t0:.2f}s')
        Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(f'/tmp/e3d/f_{tt:05.1f}.png')
