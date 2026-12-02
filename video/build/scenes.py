"""Scene renderers for the ASUS PN64 explainer. Each scene: fn(t_local, scene_info) -> float32 canvas."""
import os, math, json
import numpy as np
from PIL import Image, ImageDraw
from engine import *

ASSETS = os.path.join(BUILD, 'assets')
with open(os.path.join(BUILD, 'timeline.json')) as f:
    TL = json.load(f)
SPR = {}
DUST = None
TRACES = None
HEXPOOL = None
ICO = None
SCANLINES = None


# ----------------------------------------------------------------------------- assets
def load_assets():
    global DUST, TRACES, HEXPOOL, ICO, SCANLINES
    if SPR:
        return
    SPR['hero'] = Sprite.load(f'{ASSETS}/cut/pn64.png')
    for k in ['cpu', 'ram', 'ssd', 'gpu']:
        SPR[k] = Sprite.load(f'{ASSETS}/cut/{k}.png')
    for k in ['pn64_desk', 'gpu_uhd', 'cpu_12gen', 'ram_16gb', 'ssd_480']:
        SPR['ph_' + k] = Sprite.load(f'{ASSETS}/photo/{k}.png')
    DUST = Dust(170, 5)
    TRACES = make_traces()
    rng = np.random.default_rng(21)
    HEXPOOL = ['%04X%04X' % (rng.integers(0, 65535), rng.integers(0, 65535)) for _ in range(48)]
    ICO = make_ico()
    sl = np.zeros((230, 380), np.float32); sl[1::3] = 1.0
    SCANLINES = sl


def make_traces(n=30, seed=11):
    rng = np.random.default_rng(seed)
    paths = []
    for i in range(n):
        th = i / n * 2 * math.pi + rng.uniform(-0.07, 0.07)
        r0 = rng.uniform(300, 360)
        x = math.cos(th) * r0 * 1.25; y = math.sin(th) * r0 * 0.72
        pts = [(x, y)]
        d = th + rng.uniform(-0.25, 0.25)
        nseg = int(rng.integers(2, 5))
        for _ in range(nseg):
            L = rng.uniform(70, 170)
            x += math.cos(d) * L; y += math.sin(d) * L
            pts.append((x, y))
            d += rng.choice([-1, 1]) * math.pi / 4 * rng.choice([1.0, 0.5])
        arr = np.array(pts, np.float32)
        seg = np.linalg.norm(np.diff(arr, axis=0), axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        paths.append((arr, cum))
    return paths


def make_ico():
    phi = (1 + 5 ** 0.5) / 2
    v = np.array([[0, 1, phi], [0, -1, phi], [0, 1, -phi], [0, -1, -phi], [1, phi, 0], [-1, phi, 0],
                  [1, -phi, 0], [-1, -phi, 0], [phi, 0, 1], [-phi, 0, 1], [phi, 0, -1], [-phi, 0, -1]], np.float32)
    v /= np.linalg.norm(v[0])
    D = np.linalg.norm(v[:, None] - v[None, :], axis=2)
    emin = D[D > 0].min()
    E = [(i, j) for i in range(12) for j in range(i + 1, 12) if D[i, j] < emin * 1.05]
    F = [(i, j, k) for i in range(12) for j in range(i + 1, 12) for k in range(j + 1, 12)
         if D[i, j] < emin * 1.05 and D[i, k] < emin * 1.05 and D[j, k] < emin * 1.05]
    return v, E, F


def ico_project(t, scale):
    v, E, F = ICO
    rx = 0.45 + 0.25 * math.sin(t * 0.5); ry = t * 0.7
    cx, sx = math.cos(rx), math.sin(rx); cy, sy = math.cos(ry), math.sin(ry)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    p = v @ Ry.T @ Rx.T
    z = p[:, 2] + 3.4
    return np.dstack([p[:, 0] / z * 2.8 * scale, p[:, 1] / z * 2.8 * scale])[0], p


# ----------------------------------------------------------------------------- shared helpers
def splat_points(canvas, xs, ys, br, color, blur=1.0, gain=1.0):
    if len(xs) == 0:
        return
    hw, hh = W // 2, H // 2
    xs = np.asarray(xs) * 0.5; ys = np.asarray(ys) * 0.5
    ix = np.floor(xs).astype(np.int64); iy = np.floor(ys).astype(np.int64)
    fx = (xs - ix).astype(np.float32); fy = (ys - iy).astype(np.float32)
    idx = iy * hw + ix
    lr = np.zeros(hh * hw, np.float32)
    for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        ii = np.clip(idx + dy * hw + dx, 0, lr.size - 1)
        lr += np.bincount(ii, weights=(br * wgt).astype(np.float64), minlength=lr.size).astype(np.float32)
    lr = gaussian_filter(lr.reshape(hh, hw), blur)
    up = np.asarray(Image.fromarray(np.ascontiguousarray(lr), 'F').resize((W, H), Image.BILINEAR))
    canvas += up[..., None] * np.asarray(color, np.float32) * gain


def new_canvas(t, energy=1.0, grid=0.10, beam_amt=1.0, dust=0.35, pan=(0.0, 0.0)):
    c = bg_base().copy()
    ba, bb = beams()
    a = (0.10 + 0.05 * math.sin(t * 0.7)) * energy * beam_amt
    add_mask(c, ba, -260 + 110 * math.sin(t * 0.21) + pan[0] * 0.25, -320 + pan[1] * 0.25, C['blue'], a)
    add_mask(c, bb, 940 + 110 * math.sin(t * 0.17 + 2.0) + pan[0] * 0.25, -360 + pan[1] * 0.25, C['violet'], a * 0.85)
    if grid > 0:
        draw_grid(c, t, grid * energy, pan=pan)
    if dust > 0:
        DUST.render(c, t, C['ice'], dust * energy, pan)
    return c


_BAR = None


def bar():
    global _BAR
    if _BAR is None:
        n = W - 144
        g = np.linspace(0, 1, n, dtype=np.float32)[None, :, None]
        col = C['blue'][None, None, :] * (1 - g) + C['violet'][None, None, :] * g
        col = np.broadcast_to(col, (3, n, 3)).copy()
        a = np.ones((3, n, 1), np.float32); a[0] *= 0.45; a[-1] *= 0.45
        _BAR = Sprite(np.dstack([col, a]).astype(np.float32))
    return _BAR


def hud_alpha(t, s, base=1.0):
    dur = s['end'] - s['start']
    return base * smoothstep(0.15, 0.6, t) * (1 - smoothstep(dur - 0.55, dur - 0.15, t))


def hud(c, alpha, idx, name):
    if alpha <= 0.002:
        return
    y = H - 86
    draw_text(c, f'{idx:02d}', 72, y, alpha * 0.95, 'mono_bold', 26, C['blue'])
    draw_text(c, '/ 07', 118, y + 2, alpha * 0.55, 'mono', 20, C['ice'])
    draw_text(c, name.upper(), 176, y, alpha * 0.85, 'mono_med', 19, C['ice'], tracking=4)
    draw_text(c, 'ASUS · EXPERTCENTER PN64', W - 72, y + 2, alpha * 0.55, 'mono', 17, C['ice'], align='right', tracking=3)
    b = bar(); p = clamp01(STATE['t'] / STATE['total'])
    blit(c, b, 72 + b.w / 2, H - 54, alpha * 0.14)
    wbar = max(2, int(b.w * p))
    blit(c, Sprite(b.rgba[:, :wbar]), 72 + wbar / 2, H - 54, alpha * 0.95)
    L = Layer(); a_ = 40
    for (x, sgn) in ((72, 1), (W - 72, -1)):
        L.line([(x, 60), (x + sgn * a_, 60)], 1); L.line([(x, 60), (x, 60 + a_)], 1)
    L.finish(c, C['ice'], alpha * 0.35)


def eyebrow(c, text, x, y, t, t0, color=None):
    a = smoothstep(t0, t0 + 0.5, t)
    if a <= 0:
        return
    col = color if color is not None else C['blue']
    L = Layer(); L.rect(x - 22, y - 5, x - 10, y + 7, fill=255); L.finish(c, col, a, glow=2)
    draw_text(c, text, x, y, a * 0.95, 'mono_med', 22, col, tracking=6)


def typewriter(c, text, x, y, t, t0, speed=36, size=25, color=None, prefix=True):
    a = smoothstep(t0, t0 + 0.2, t)
    if a <= 0:
        return
    xx = x
    if prefix:
        draw_text(c, '›', x, y, a, 'mono_bold', size, C['blue']); xx = x + size * 1.2
    k = int(max(0.0, t - t0) * speed)
    if k <= 0:
        return
    s = text[:min(len(text), k)]
    w, h = draw_text(c, s, xx, y, a, 'mono_med', size, C['ice'] if color is None else color)
    if k < len(text) and int(t * 3) % 2 == 0:
        L = Layer(); L.rect(xx + w - 10, y - size * 0.5, xx + w - 2, y + size * 0.5, fill=255); L.finish(c, C['cyan'], a)


def photo_card(c, key, cx, cy, width, alpha, label=None, color=None, drift=(0.0, 0.0)):
    if alpha <= 0.002:
        return
    spr = SPR['ph_' + key]; col = C['blue'] if color is None else color
    v = spr.scaled(width / spr.w, blur=max(0.0, 3.0 * (1 - alpha)))
    cx += drift[0]; cy += drift[1]
    blit(c, v.glow(22, col), cx, cy, alpha * 0.45, 'add')
    blit(c, v, cx, cy, alpha)
    h = v.h
    L = Layer()
    L.rect(cx - width / 2 - 6, cy - h / 2 - 6, cx + width / 2 + 6, cy + h / 2 + 6, outline=255, w=2)
    L.finish(c, col, alpha * 0.9, glow=2, glow_gain=0.6)
    if label:
        draw_text(c, label, cx, cy + h / 2 + 24, alpha * 0.8, 'mono', 15, C['ice'], align='center', tracking=3)


def label_tag(c, lab, sub, x, y, a):
    if a <= 0:
        return
    dy = 14 * (1 - a)
    draw_text(c, lab, x, y + dy, a, 'bold', 30, C['white'], align='center')
    draw_text(c, sub, x, y + 32 + dy, a * 0.85, 'mono', 15, C['ice'], align='center', tracking=3)


# ----------------------------------------------------------------------------- geometry helpers (CPU)
def draw_traces(c, t, cc, zoom, prog):
    if prog <= 0:
        return
    L = Layer(); P = Layer()
    for k, (arr, cum) in enumerate(TRACES):
        pts = [(cc[0] + x * zoom, cc[1] + y * zoom) for x, y in arr]
        cz = cum * zoom
        total = cz[-1]; cut = total * prog
        part = [pts[0]]
        for j in range(1, len(pts)):
            if cz[j] <= cut:
                part.append(pts[j])
            else:
                r = (cut - cz[j - 1]) / max(1e-6, cz[j] - cz[j - 1])
                part.append((lerp(pts[j - 1][0], pts[j][0], r), lerp(pts[j - 1][1], pts[j][1], r)))
                break
        L.line(part, 2, 150)
        if prog > 0.6:
            per = 0.8 + 0.13 * (k % 3); ph = k * 0.37
            u = ((t / per) + ph) % 1.0
            if k % 2:
                u = 1 - u
            d = u * total
            j = int(np.searchsorted(cz, d, side='right')) - 1
            j = min(max(j, 0), len(pts) - 2)
            r = 0 if cz[j + 1] == cz[j] else (d - cz[j]) / (cz[j + 1] - cz[j])
            P.circle(lerp(pts[j][0], pts[j + 1][0], r), lerp(pts[j][1], pts[j + 1][1], r), 3.5)
    L.finish(c, C['blue'], 0.9, glow=3, glow_gain=0.8)
    P.finish(c, C['cyan'], 0.9 * clamp01((prog - 0.6) / 0.4), glow=5, glow_gain=1.5)


def energy_rings(c, t, cc, zoom, alpha):
    if alpha <= 0:
        return
    L = Layer()
    for j in range(3):
        age = (t % 0.5) + 0.5 * j
        p = age / 1.5
        L.circle(cc[0], cc[1], (80 + 520 * p) * zoom, outline=int(255 * (1 - p) ** 2 * alpha), w=2)
    L.finish(c, C['blue'], 1.0, glow=5, glow_gain=0.9)


# die box inside the CPU cutout (relative to sprite size) — tune after inspecting the keyed image
DIE = {'cx': 0.51, 'cy': 0.43, 'w': 0.28, 'h': 0.24}


def cores_overlay(c, t, cc, zoom, a, disp_w):
    if a <= 0:
        return
    spr_h = disp_w * SPR['cpu'].h / SPR['cpu'].w
    dw = DIE['w'] * disp_w * zoom; dh = DIE['h'] * spr_h * zoom
    x0 = cc[0] - dw / 2 + (DIE['cx'] - 0.5) * disp_w * zoom; y0 = cc[1] - dh / 2 + (DIE['cy'] - 0.5) * spr_h * zoom
    cols, rows = 7, 2
    cw = dw / cols; ch = dh / rows
    L = Layer()
    for r in range(rows):
        for q in range(cols):
            xa = x0 + q * cw + 3; ya = y0 + r * ch + 3
            L.rect(xa, ya, xa + cw - 6, ya + ch - 6, outline=int(255 * a * 0.8), w=1)
    L.finish(c, C['cyan'], a, glow=2, glow_gain=0.6)
    F = Layer()
    for r in range(rows):
        for q in range(cols):
            i = r * cols + q
            act = max(0.0, math.sin(t * 3.1 + i * 1.9)) ** 2
            if act < 0.05:
                continue
            xa = x0 + q * cw + 4; ya = y0 + r * ch + 4
            F.rect(xa, ya, xa + cw - 8, ya + ch - 8, fill=int(255 * act * a))
    F.finish(c, C['blue'], 0.40, glow=3)


def data_stream(c, t, x, y0, rows, a):
    if a <= 0:
        return
    step = 46
    for j in range(rows):
        k = (j + int(t * 9)) % len(HEXPOOL)
        fade = min(1.0, j / 2.0, (rows - 1 - j) / 2.0)
        draw_text(c, '0x' + HEXPOOL[k], x, y0 + j * step, a * 0.5 * fade, 'mono', 18, C['cyan'], align='right')


def load_bars(c, t, x, ybase, a):
    if a <= 0:
        return
    draw_text(c, 'CARGA POR NÚCLEO', x, ybase - 130, a * 0.8, 'mono', 16, C['ice'], tracking=3)
    L = Layer(); n = 14; bw = 22; gap = 7
    for i in range(n):
        hgt = (24 + 80 * (0.5 + 0.5 * math.sin(t * 4.2 + i * 1.3)) * (0.55 + 0.45 * math.sin(t * 0.7 + i * 0.8))) * a
        L.rect(x + i * (bw + gap), ybase - hgt, x + i * (bw + gap) + bw, ybase, fill=int(255 * min(1.0, 0.4 + hgt / 100)))
    L.finish(c, C['cyan'], 0.9, glow=3, glow_gain=0.6)
    B = Layer(); B.line([(x - 4, ybase), (x + n * (bw + gap), ybase)], 1); B.finish(c, C['ice'], 0.5 * a)


# ----------------------------------------------------------------------------- geometry helpers (GPU)
def ico_wire(c, t, cx, cy, scale, a, color):
    if a <= 0:
        return
    pts, _ = ico_project(t, scale)
    L = Layer()
    for i, j in ICO[1]:
        L.line([(cx + pts[i, 0], cy + pts[i, 1]), (cx + pts[j, 0], cy + pts[j, 1])], 2)
    for p in pts:
        L.circle(cx + p[0], cy + p[1], 3)
    L.finish(c, color, a, glow=4, glow_gain=0.8)


def ico_shaded(c, t, cx, cy, scale, a, sweep=None):
    if a <= 0:
        return
    pts, p = ico_project(t, scale)
    S = int(scale * 3.4)
    img = Image.new('RGB', (S, S), (0, 0, 0)); msk = Image.new('L', (S, S), 0)
    di = ImageDraw.Draw(img); dm = ImageDraw.Draw(msk)
    Ldir = np.array([-0.35, 0.55, -0.75], np.float32); Ldir /= np.linalg.norm(Ldir)
    faces = sorted(ICO[2], key=lambda f: -p[list(f), 2].mean())
    c0 = np.array((0.10, 0.28, 0.85), np.float32); c1 = np.array((0.60, 0.88, 1.0), np.float32)
    for (i, j, k) in faces:
        a_, b_, c_ = p[i], p[j], p[k]
        n = np.cross(b_ - a_, c_ - a_); n /= (np.linalg.norm(n) + 1e-6)
        sh = abs(float(n @ Ldir))
        col = c0 * (1 - sh) + c1 * sh
        tri = [(S / 2 + pts[q, 0], S / 2 + pts[q, 1]) for q in (i, j, k)]
        di.polygon(tri, fill=tuple(int(255 * v) for v in col))
        dm.polygon(tri, fill=255)
    m = np.asarray(msk).astype(np.float32) / 255
    if sweep is not None:
        xs = np.arange(S, dtype=np.float32)[None, :]
        m = m * np.clip((sweep * (S + 20) - 10 - xs) / 10.0, 0, 1)
    rgb = np.asarray(img).astype(np.float32) / 255
    spr = Sprite(np.dstack([rgb * m[..., None], m]).astype(np.float32))
    blit(c, spr, cx, cy, a, 'over')
    if sweep is not None:
        L = Layer(); x = cx - S / 2 - 10 + sweep * (S + 20)
        L.line([(x, cy - S / 2), (x, cy + S / 2)], 2); L.finish(c, C['cyan'], a * 0.9, glow=5)


def monitor(c, cx, cy, w, h, a):
    if a <= 0:
        return
    L = Layer(); L.rect(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, fill=int(40 * a), outline=255, w=2, radius=10)
    L.line([(cx - 30, cy + h / 2), (cx - 42, cy + h / 2 + 26)], 3); L.line([(cx + 30, cy + h / 2), (cx + 42, cy + h / 2 + 26)], 3)
    L.line([(cx - 56, cy + h / 2 + 26), (cx + 56, cy + h / 2 + 26)], 3)
    L.finish(c, C['ice'], a, glow=4, glow_gain=0.5)


# ----------------------------------------------------------------------------- components (shared by despiece/final)
COMPS = [('cpu', 440, 330, 560, 0.0, 'CPU', 'INTEL CORE · 12.ª GEN'),
         ('ram', 1480, 330, 600, 0.9, 'RAM', '16 GB DDR5 · 2 MÓDULOS'),
         ('ssd', 440, 700, 500, 1.7, 'SSD', '480 GB · SATA III'),
         ('gpu', 1480, 700, 520, 2.6, 'GPU', 'INTEL UHD INTEGRADA')]


# ============================================================================= SCENES
HOOK_COMPS = [('cpu', 430, 300, 450, 0.0, '', ''), ('ram', 1490, 300, 480, 0.9, '', ''),
              ('ssd', 430, 710, 400, 1.7, '', ''), ('gpu', 1490, 710, 420, 2.6, '', '')]


def scene_hook(t, s):
    """Cold open (2.4 s): exploded composition + '¿QUÉ HAY DENTRO?' then a hard smash-cut into the intro."""
    dur = s['end'] - s['start']
    c = new_canvas(t, 1.0, grid=0.12, beam_amt=1.2)
    push = ease_in_cubic(clamp01((t - (dur - 0.45)) / 0.45))
    zoom = lerp(1.16, 1.0, ease_out_cubic(t / dur)) * (1 + 0.10 * math.exp(-t * 7)) * (1 + 0.22 * push)
    hc = (960, 540)
    a = smoothstep(0, 0.2, t)
    hv = SPR['hero'].scaled(0.55 * zoom, angle=-1.5 * math.sin(t * 2.0) * push)
    blit(c, hv.glow(30, C['blue']), hc[0], hc[1], 0.3 + 0.3 * beat(t, 0.5), 'add')
    blit(c, hv, hc[0], hc[1], a)
    for i, (key, tx, ty, wdt, ph, lab, sub) in enumerate(HOOK_COMPS):
        spr = SPR[key]
        x = hc[0] + (tx - hc[0]) * zoom; y = hc[1] + (ty - hc[1]) * zoom
        v = spr.scaled(wdt / spr.w * zoom, angle=2.5 * math.sin(t * 0.9 + ph))
        blit(c, v.glow(26, C['violet'] if i % 2 else C['blue']), x, y, 0.45, 'add')
        blit(c, v, x, y, a)
    draw_text(c, 'ASUS EXPERTCENTER PN64', 960, 150, smoothstep(0.3, 0.7, t) * 0.9, 'mono_med', 26, C['blue'], align='center', tracking=10)
    kinetic_text(c, '¿QUÉ HAY DENTRO?', 960, 905, t, 0.12, stagger=0.035, dur=0.4, size=104, fname='black',
                 color=C['white'], tracking=4, dy=50, blur=14, glow=C['violet'], glow_gain=0.6, scale_from=1.3)
    return c


def scene_intro(t, s):
    dur = s['end'] - s['start']
    energy = smoothstep(0.0, 1.5, t)
    c = new_canvas(t, energy=energy, grid=0.10 * smoothstep(0.2, 1.5, t))
    zoom = (1.0 + 0.07 * smoothstep(0.8, dur, t)) * STATE['kick']
    panx = 12 * math.sin(t * 0.45); pany = 6 * math.sin(t * 0.31 + 1.0)
    cx = 960 + panx * 0.5; cy = 592 + pany * 0.5
    p = smoothstep(0.1, 2.0, t)
    if p > 0:
        sc = lerp(1.30, 1.0, ease_out_cubic(p)) * 0.95 * zoom
        blur = (1 - ease_out_cubic(p)) * 16
        crack = smoothstep(dur - 0.9, dur - 0.35, t)
        sh = 4.0 * crack
        jx = sh * math.sin(t * 95); jy = sh * math.cos(t * 77)
        v = SPR['hero'].scaled(sc, blur)
        blit(c, v.glow(36, C['blue']), cx, cy, p * (0.30 + 0.25 * beat(t, 1.0)), 'add')
        if crack > 0.02:
            mid = v.h // 2; gap = 14 * crack
            blit(c, v.cropped(0, mid), cx + jx, cy - v.h / 2 + mid / 2 - gap / 2, p)
            blit(c, v.cropped(mid, v.h), cx + jx, cy - v.h / 2 + mid + (v.h - mid) / 2 + gap / 2, p)
            L = Layer(); L.line([(cx - v.w * 0.5 * crack, cy), (cx + v.w * 0.5 * crack, cy)], 3)
            L.finish(c, C['ice'], p * crack, glow=6, glow_gain=1.2)
        else:
            blit(c, v, cx + jx, cy + jy, p)
            r = v.flipped_y().faded(1.5)
            blit(c, r, cx, cy + v.h / 2 + r.h / 2 - 6, p * 0.22)
        if 2.1 <= t <= 3.4:
            light_sweep(c, v, cx + jx, cy + jy, lerp(-200, v.w + 200, (t - 2.1) / 1.3), C['ice'], 0.55, 80)
    draw_text(c, 'ASUS EXPERTCENTER · MINI PC', 960, 108, smoothstep(2.2, 2.8, t) * 0.8, 'mono_med', 22, C['blue'], align='center', tracking=9)
    kinetic_text(c, 'ASUS PN64', 960, 212, t, 1.5, stagger=0.07, dur=0.7, size=150, fname='extrabold',
                 color=C['white'], tracking=2, dy=46, blur=14, glow=C['blue'], glow_gain=0.5, scale_from=1.25)
    kinetic_text(c, 'CONOCE SUS COMPONENTES POR DENTRO', 960, 936, t, 2.7, stagger=0.022, dur=0.5, size=28,
                 fname='mono_med', color=C['ice'], tracking=7, dy=16, blur=6, scale_from=1.0)
    q = smoothstep(2.5, 3.3, t)
    if q > 0:
        L = Layer(); tw = 300 * q
        L.line([(960 - 560 - tw, 936), (960 - 560, 936)], 1); L.line([(960 + 560, 936), (960 + 560 + tw, 936)], 1)
        L.finish(c, C['blue'], 0.7 * q, glow=2)
    hud(c, hud_alpha(t, s, smoothstep(3.4, 4.9, t)), 1, 'INTRO')
    return c


def scene_despiece(t, s):
    dur = s['end'] - s['start']
    c = new_canvas(t, 1.0, grid=0.12)
    zoom = (1.0 + 0.05 * smoothstep(0, dur, t)) * STATE['kick']
    panx = 14 * math.sin(t * 0.5)
    hc = (960 + panx * 0.3, 560)
    hs = lerp(0.95, 0.58, ease_in_out_cubic(t / 0.9)) * zoom
    hv = SPR['hero'].scaled(hs)
    blit(c, hv.glow(30, C['blue']), hc[0], hc[1], 0.25 + 0.3 * beat(t, 0.5), 'add')
    blit(c, hv, hc[0], hc[1], 1.0)
    for i, (key, tx, ty, wdt, ph, lab, sub) in enumerate(COMPS):
        t0 = 0.55 + 0.14 * i
        p = clamp01((t - t0) / 1.3)
        if p <= 0:
            continue
        e = ease_out_back(p, 1.3)
        x = lerp(hc[0], tx + panx * 0.6, e); y = lerp(hc[1], ty, e) + 9 * math.sin(t * 1.3 + ph) * p
        spr = SPR[key]
        sc = wdt / spr.w * zoom * lerp(0.25, 1.0, ease_out_cubic(p))
        v = spr.scaled(sc, angle=2.0 * math.sin(t * 0.9 + ph))
        a = smoothstep(0, 0.35, p)
        blit(c, v.glow(26, C['violet'] if i % 2 else C['blue']), x, y, a * 0.4, 'add')
        blit(c, v, x, y, a)
        q = smoothstep(0.7, 1.0, p)
        if q > 0:
            dx, dy = tx - hc[0], ty - hc[1]; n = math.hypot(dx, dy); ux, uy = dx / n, dy / n
            f0, f1 = lerp(0.32, 0.78, q), 0.32
            L = Layer()
            L.line([(hc[0] + ux * n * f1, hc[1] + uy * n * f1), (hc[0] + ux * n * f0, hc[1] + uy * n * f0)], 1)
            L.circle(hc[0] + ux * n * f0, hc[1] + uy * n * f0, 4)
            L.finish(c, C['cyan'], 0.8 * a)
        label_tag(c, lab, sub, x, y + v.h / 2 + 34, smoothstep(0.85, 1.0, p))
    hud(c, hud_alpha(t, s), 2, 'DESPIECE')
    return c


def scene_cpu(t, s):
    dur = s['end'] - s['start']
    c = new_canvas(t, 1.0, grid=0.08, pan=(10 * math.sin(t * 0.4), 0))
    zoom = (1.0 + 0.03 * smoothstep(0, dur, t)) * STATE['kick']
    cc = (1280 + 3 * math.sin(t * 0.4), 560)
    draw_traces(c, t, cc, zoom, smoothstep(0.2, 1.6, t))
    energy_rings(c, t, cc, zoom, smoothstep(1.4, 2.2, t))
    spr = SPR['cpu']; disp = 780
    v = spr.scaled(disp / spr.w * zoom, angle=2.5 * math.sin(t * 0.6))
    a = smoothstep(0, 0.6, t)
    blit(c, v.glow(40, C['blue']), cc[0], cc[1], a * (0.35 + 0.25 * beat(t, 0.5)), 'add')
    blit(c, v, cc[0], cc[1], a)
    cores_overlay(c, t, cc, zoom, smoothstep(1.8, 2.6, t), disp)
    draw_text(c, '14 NÚCLEOS · 20 HILOS', cc[0], cc[1] + 235, smoothstep(2.4, 3.0, t) * 0.9, 'mono_med', 18, C['cyan'], align='center', tracking=3)
    eyebrow(c, '03 — PROCESADOR', 140, 262, t, 0.3)
    kinetic_text(c, 'Intel Core', 140, 345, t, 0.5, align='left', size=96, fname='extrabold', color=C['white'], dy=40, blur=12, glow=C['blue'], glow_gain=0.4)
    kinetic_text(c, '12.ª GENERACIÓN', 140, 438, t, 1.1, align='left', size=52, fname='bold', tracking=6, dy=26, blur=8, gradient=(C['violet'], C['blue']), scale_from=1.1)
    typewriter(c, 'Hasta 14 núcleos · 20 hilos', 140, 548, t, 2.4)
    typewriter(c, 'Hasta 4,7 GHz con Turbo Boost', 140, 604, t, 3.3)
    typewriter(c, 'cTDP 35 W · 12.ª y 13.ª gen', 140, 660, t, 4.2)
    load_bars(c, t, 140, 900, smoothstep(3.0, 3.6, t))
    data_stream(c, t, 1880, 330, 13, smoothstep(1.5, 2.2, t))
    photo_card(c, 'cpu_12gen', 1640, 170, 360, smoothstep(2.0, 2.8, t), label='REFERENCIA', drift=(6 * math.sin(t * 0.5), 0))
    hud(c, hud_alpha(t, s), 3, 'PROCESADOR')
    return c


def scene_ram(t, s):
    dur = s['end'] - s['start']
    c = new_canvas(t, 1.0, grid=0.10, pan=(8 * math.sin(t * 0.4), 0))
    zoom = (1.0 + 0.03 * smoothstep(0, dur, t)) * STATE['kick']
    draw_text(c, 'DDR5', 1480, 420, 0.045 * smoothstep(0.5, 2.0, t), 'black', 420, C['blue'], align='center', blur=6, mode='add')
    bq = smoothstep(0.1, 0.9, t)
    if bq > 0:
        quad = [(640, 330), (1300, 300), (1345, 820), (600, 850)]
        B = Layer(); B.poly(quad, fill=int(120 * bq))
        B.finish(c, (0.05, 0.09, 0.20), 1.0, mode='over')
        B2 = Layer(); B2.line(quad + [quad[0]], 2)
        for i in range(1, 6):
            f = i / 6
            B2.line([(lerp(640, 600, f), lerp(330, 850, f)), (lerp(1300, 1345, f), lerp(300, 820, f))], 1, 90)
        B2.finish(c, C['blue'], 0.6 * bq, glow=4)
    sa = smoothstep(0.3, 0.8, t)
    if sa > 0:
        L = Layer()
        L.line([(700, 580), (1220, 572)], 2); L.line([(690, 780), (1230, 772)], 2)
        L.finish(c, C['violet'], 0.7 * sa, glow=4)
    spr = SPR['ram']; sc = 500 / spr.w * zoom
    for i, (ty, t0) in enumerate(((468, 0.6), (668, 1.5))):
        p = clamp01((t - t0) / 0.9)
        if p <= 0:
            continue
        a = smoothstep(0, 0.3, p)
        y = ty - 520 * (1 - ease_out_back(p, 1.1))
        x = 960 + (10 if i else 0) + 8 * math.sin(t * 0.8 + i)
        v = spr.scaled(sc, angle=1.2 * math.sin(t * 0.7 + i * 2))
        blit(c, v.glow(24, C['violet']), x, y, a * 0.35, 'add')
        blit(c, v, x, y, a)
        if p >= 1:
            fl = math.exp(-(t - t0 - 0.9) * 6)
            if fl > 0.02:
                blit(c, v.glow(30, C['white']), x, y, 0.8 * fl, 'add')
    ca = smoothstep(1.9, 2.3, t)
    if ca > 0:
        val = int(round(16 * ease_out_cubic((t - 2.0) / 1.4)))
        wv, _ = draw_text(c, f'{val}', 140, 470, ca, 'extrabold', 120, C['white'], align='left')
        draw_text(c, 'GB', 140 + wv + 8, 500, ca, 'bold', 48, C['cyan'], align='left')
    for i, (t0, col) in enumerate(((2.2, C['cyan']), (2.7, C['violet']))):
        b = smoothstep(t0, t0 + 0.7, t)
        if b <= 0:
            continue
        y = 596 + i * 62
        draw_text(c, f'MÓDULO {i + 1} · 8 GB', 140, y, b * 0.9, 'mono_med', 18, C['ice'], tracking=2)
        L = Layer(); L.rect(140, y + 30, 500, y + 40, fill=46); L.finish(c, C['ice'], 1.0)
        L = Layer(); L.rect(140, y + 30, 140 + 360 * ease_out_cubic(b), y + 40, fill=255); L.finish(c, col, 0.9, glow=3)
    typewriter(c, 'DDR5-4800 MT/s · 2 × SO-DIMM', 140, 736, t, 3.8)
    typewriter(c, 'Ampliable hasta 32 GB · doble canal', 140, 792, t, 4.6)
    ba = smoothstep(3.0, 3.6, t)
    if ba > 0:
        bx0, bx1, by = 1345, 1700, 560
        L = Layer(); L.line([(bx0, by - 12), (bx1, by - 12)], 2); L.line([(bx0, by + 12), (bx1, by + 12)], 2)
        L.finish(c, C['blue'], 0.6 * ba, glow=3)
        I = Layer(); I.rect(1725, 505, 1835, 615, fill=int(60 * ba), outline=255); I.rect(1750, 530, 1810, 590, outline=255, w=1)
        for k in range(4):
            I.line([(1735 + k * 25, 505), (1735 + k * 25, 495)], 2); I.line([(1735 + k * 25, 615), (1735 + k * 25, 625)], 2)
        I.finish(c, C['ice'], 0.9 * ba, glow=3, glow_gain=0.5)
        draw_text(c, 'CPU', 1780, 652, ba * 0.8, 'mono_med', 16, C['ice'], align='center', tracking=3)
        rng = np.random.default_rng(9)
        P0, P1 = Layer(), Layer(); span = bx1 - bx0
        for k in range(14):
            spd = 380 + 220 * rng.uniform(); off = rng.uniform(); lane = k % 2
            u = (t * spd / span + off) % 1.0
            if lane == 1:
                u = 1 - u
            x = bx0 + u * span; y = by + (-12 if lane == 0 else 12)
            (P0 if lane == 0 else P1).rect(x - 12, y - 4, x + 12, y + 4, fill=255)
        P0.finish(c, C['cyan'], 0.9 * ba, glow=4); P1.finish(c, C['violet'], 0.9 * ba, glow=4)
        for k in range(3):
            cyc = (t * 0.9 + k * 0.33) % 1.0
            if 0.15 < cyc < 0.85:
                la = math.sin((cyc - 0.15) / 0.7 * math.pi)
                draw_text(c, '0x' + HEXPOOL[(k * 7) % len(HEXPOOL)], 1420 + k * 90, by - 44, la * 0.7 * ba, 'mono', 15, C['cyan'], align='center')
    eyebrow(c, '04 — MEMORIA RAM', 140, 262, t, 0.3)
    kinetic_text(c, 'Memoria', 140, 345, t, 0.5, align='left', size=96, fname='extrabold', color=C['white'], dy=40, blur=12, glow=C['violet'], glow_gain=0.4)
    photo_card(c, 'ram_16gb', 1640, 170, 380, smoothstep(3.0, 3.8, t), label='REFERENCIA', color=C['violet'], drift=(6 * math.sin(t * 0.5), 0))
    hud(c, hud_alpha(t, s), 4, 'MEMORIA RAM')
    return c


def scene_gpu(t, s):
    dur = s['end'] - s['start']
    c = new_canvas(t, 1.0, grid=0.08)
    p = clamp01(t / 1.6)
    if p < 1:
        spr = SPR['gpu']; v = spr.scaled(lerp(0.75, 2.4, ease_in_cubic(p)), blur=10 * ease_in_cubic(p))
        a = 1 - smoothstep(0.55, 1.0, p)
        blit(c, v.glow(40, C['violet']), 1200, 520, a * 0.4, 'add')
        blit(c, v, 1200, 520, a)
    pa = smoothstep(1.0, 1.8, t)
    if pa > 0:
        S1 = (800, 520); S2 = (1200, 520); S3 = (1600, 520)
        ico_wire(c, t, S1[0], S1[1], 130, pa, C['cyan'])
        ico_shaded(c, t, S2[0], S2[1], 130, pa, sweep=clamp01((t * 0.45) % 1.3 - 0.15))
        L = Layer(); L.line([(S1[0] + 170, 520), (S2[0] - 170, 520)], 1); L.line([(S2[0] + 170, 520), (S3[0] - 200, 520)], 1)
        L.finish(c, C['blue'], 0.5 * pa, glow=2)
        Pk = Layer()
        for k in range(16):
            u = (t * 0.9 + k / 16) % 1.0
            Pk.circle(lerp(S1[0] + 170, S2[0] - 170, u), 520, 2.5)
            Pk.circle(lerp(S2[0] + 170, S3[0] - 200, (u + 0.5) % 1.0), 520, 2.5)
        Pk.finish(c, C['cyan'], 0.9 * pa, glow=4)
        for lab, S in (('GEOMETRÍA', S1), ('SOMBREADO', S2), ('SALIDA 4K', S3)):
            draw_text(c, lab, S[0], 720, pa * 0.7, 'mono', 15, C['ice'], align='center', tracking=3)
        ma = smoothstep(1.6, 2.4, t)
        monitor(c, S3[0], S3[1], 380, 230, ma)
        if ma > 0:
            ico_shaded(c, t, S3[0], S3[1], 62, ma)
            add_mask(c, SCANLINES, S3[0] - 190, S3[1] - 115, (0, 0, 0), 0.35 * ma, 'over')
            L = Layer(); L.rect(S3[0] + 118, S3[1] - 104, S3[0] + 182, S3[1] - 64, fill=int(230 * ma), radius=6)
            L.finish(c, C['blue'], ma, glow=3, glow_gain=0.6)
            draw_text(c, '4K', S3[0] + 150, S3[1] - 84, ma, 'mono_bold', 20, C['white'], align='center')
    for k in range(4):
        q = clamp01((t - 5.4 - 0.25 * k) / 0.5)
        if q <= 0:
            continue
        e = ease_out_back(q); x = 1470 + k * 86; y = 860
        L = Layer(); L.rect(x - 32, y - 22, x + 32, y + 16, outline=255, w=2, radius=4)
        L.line([(x, y + 16), (x, y + 26)], 2); L.line([(x - 14, y + 26), (x + 14, y + 26)], 2)
        L.finish(c, C['cyan'], 0.9 * e, glow=3, glow_gain=0.6)
        draw_text(c, '4K', x, y - 3, e, 'mono_bold', 14, C['white'], align='center')
    draw_text(c, 'HASTA 4 MONITORES 4K', 1599, 920, smoothstep(5.4, 6.0, t) * 0.85, 'mono_med', 16, C['ice'], align='center', tracking=3)
    eyebrow(c, '05 — GRÁFICA INTEGRADA', 140, 262, t, 0.3)
    kinetic_text(c, 'Intel UHD', 140, 345, t, 0.5, align='left', size=96, fname='extrabold', color=C['white'], dy=40, blur=12, glow=C['violet'], glow_gain=0.45)
    kinetic_text(c, 'GRAPHICS', 140, 438, t, 1.1, align='left', size=52, fname='bold', tracking=10, dy=26, blur=8, color=C['violet'], scale_from=1.1)
    typewriter(c, 'Integrada en el procesador', 140, 548, t, 2.6)
    typewriter(c, 'Hasta 4 monitores 4K', 140, 604, t, 3.5)
    typewriter(c, 'HDMI 2.1 · DisplayPort 1.4 · USB-C', 140, 660, t, 4.4)
    typewriter(c, 'Iris Xe en modelos i5 / i7', 140, 716, t, 5.3)
    photo_card(c, 'gpu_uhd', 1640, 170, 360, smoothstep(2.4, 3.2, t), label='REFERENCIA', color=C['violet'], drift=(6 * math.sin(t * 0.5), 0))
    hud(c, hud_alpha(t, s), 5, 'GRÁFICA')
    return c


def scene_ssd(t, s):
    dur = s['end'] - s['start']
    c = new_canvas(t, 1.0, grid=0.08)
    cx, cy = 1200, 530
    spr = SPR['ssd']; v = spr.scaled(760 / spr.w, angle=1.5 * math.sin(t * 0.5))
    a = smoothstep(0, 0.7, t)
    blit(c, v.glow(40, C['blue']), cx, cy, a * (0.3 + 0.3 * beat(t, 0.5)), 'add')
    blit(c, v, cx, cy, a)
    # x-ray scan + NAND blocks
    active = None
    for (t0, t1) in [(1.0, 2.8), (5.2, 7.0)]:
        if t0 <= t <= t1:
            active = (t0, t1)
    finished = t >= 2.8
    if active or finished:
        bx = None
        if active:
            q = ease_in_out_cubic((t - active[0]) / (active[1] - active[0]))
            bx = lerp(cx - v.w * 0.55, cx + v.w * 0.55, q)
        hw, hh = v.w, v.h; x0 = int(cx - hw / 2); y0 = int(cy - hh / 2)
        m = np.zeros((hh, hw), np.float32)
        for r in range(8):
            for k in range(14):
                xa = int(hw * 0.14 + k * hw * 0.72 / 14 + 3); ya = int(hh * 0.20 + r * hh * 0.60 / 8 + 3)
                xb = int(hw * 0.14 + (k + 1) * hw * 0.72 / 14 - 3); yb = int(hh * 0.20 + (r + 1) * hh * 0.60 / 8 - 3)
                cxc = x0 + (xa + xb) / 2
                if active:
                    val = 0.85 if abs(cxc - bx) < 70 else (0.24 if cxc < bx else 0.05)
                else:
                    val = 0.26
                m[ya:yb, xa:xb] = val
        add_mask(c, v.rgba[..., 3] * m, x0, y0, C['cyan'], 0.8 * a, 'add')
        if active:
            X = Layer(); X.line([(bx, cy - v.h * 0.45), (bx, cy + v.h * 0.45)], 2); X.finish(c, C['cyan'], 0.9 * a, glow=5)
    # source icon
    ia = smoothstep(2.6, 3.2, t)
    if ia > 0:
        L = Layer()
        for k in range(3):
            yk = 500 + k * 18
            L.ellipse(1760, yk, 46, 12, outline=255, w=2)
        L.line([(1714, 500), (1714, 536)], 2); L.line([(1806, 500), (1806, 536)], 2)
        L.finish(c, C['ice'], 0.9 * ia, glow=3, glow_gain=0.5)
        draw_text(c, 'TUS ARCHIVOS', 1760, 600, ia * 0.85, 'mono_med', 15, C['ice'], align='center', tracking=3)
    # data particles + speed lines
    src = (1760, 530)
    for (t0, t1, col, direction, seed) in ((3.0, 5.0, C['cyan'], -1, 4), (5.4, 7.4, C['violet'], 1, 6)):
        if t0 - 0.2 <= t <= t1 + 0.4:
            env = smoothstep(t0 - 0.2, t0 + 0.3, t) * (1 - smoothstep(t1 - 0.1, t1 + 0.4, t))
            n = 220; rng = np.random.default_rng(seed)
            offs = rng.uniform(0, 1, n); sp = rng.uniform(0.6, 1.1, n); amp = rng.uniform(-70, 70, n); rad = rng.uniform(-1, 1, n)
            u = (offs + (t - t0) * sp * 0.9) % 1.0
            A, B = ((src[0], src[1]), (cx + 190, cy)) if direction < 0 else ((cx + 190, cy), (src[0], src[1]))
            xs = A[0] + (B[0] - A[0]) * u; ys = A[1] + (B[1] - A[1]) * u + (amp + rad * 90) * np.sin(u * math.pi)
            splat_points(c, xs, ys, np.full(n, env, np.float32), col, blur=1.2, gain=3.0)
            SL = Layer()
            for k in range(10):
                u2 = (t * 1.5 + k * 0.37) % 1.0
                x = lerp(cx - 520, cx + 520, u2) if direction < 0 else lerp(cx + 520, cx - 520, u2)
                y = cy - 160 + (k * 53) % 320; ln = 60 + 24 * ((k * 7) % 5)
                SL.line([(x, y), (x + (-ln if direction < 0 else ln), y)], 1)
            SL.finish(c, col, 0.35 * env, glow=2)
    for i, (t0, lab, val, col) in enumerate(((4.0, 'SSD SATA III', '6 Gb/s', C['cyan']), (4.9, 'M.2 NVMe · PCIe 4.0', 'HASTA 8 GB/s', C['violet']))):
        b = smoothstep(t0, t0 + 1.0, t)
        if b <= 0:
            continue
        y = 790 + i * 62
        draw_text(c, lab, 140, y, b * 0.9, 'mono_med', 17, C['ice'], tracking=2)
        draw_text(c, val, 560, y, b, 'mono_bold', 20, col, align='right')
        L = Layer(); L.rect(140, y + 30, 560, y + 38, fill=46); L.finish(c, C['ice'], 1.0)
        L = Layer(); L.rect(140, y + 30, 140 + 420 * ease_out_cubic(b), y + 38, fill=255); L.finish(c, col, 0.9, glow=3)
    eyebrow(c, '06 — ALMACENAMIENTO', 140, 262, t, 0.3)
    kinetic_text(c, 'SSD', 140, 345, t, 0.5, align='left', size=130, fname='extrabold', color=C['white'], dy=40, blur=12, glow=C['blue'], glow_gain=0.4)
    ca = smoothstep(1.0, 1.4, t)
    if ca > 0:
        draw_text(c, f'{int(round(480 * ease_out_cubic((t - 1.0) / 1.0)))} GB', 140, 470, ca, 'bold', 64, C['cyan'], align='left')
    typewriter(c, 'SATA III · 2,5 pulgadas', 140, 580, t, 2.6)
    typewriter(c, 'Sin partes móviles · silencioso', 140, 636, t, 3.4)
    photo_card(c, 'ssd_480', 1640, 170, 360, smoothstep(2.0, 2.8, t), label='REFERENCIA', drift=(6 * math.sin(t * 0.5), 0))
    hud(c, hud_alpha(t, s), 6, 'ALMACENAMIENTO')
    return c


def scene_final(t, s):
    dur = s['end'] - s['start']
    c = new_canvas(t, 1.0, grid=0.10 * smoothstep(0, 2, t), beam_amt=1.2)
    zoom = lerp(1.02, 0.96, smoothstep(0, dur, t)) * STATE['kick']
    hc = (960, 570)
    T_HIT = 2.1
    for i, (key, tx, ty, wdt, ph, lab, sub) in enumerate(COMPS):
        t0 = 0.15 + 0.1 * i; p = clamp01((t - t0) / 1.5)
        if p >= 1:
            continue
        e = ease_in_cubic(p)
        x = lerp(tx, hc[0], e); y = lerp(ty, hc[1], e)
        spr = SPR[key]; sc = wdt / spr.w * zoom * lerp(1.0, 0.15, e)
        a = 1 - smoothstep(0.7, 1.0, p)
        v = spr.scaled(sc, angle=2.0 * math.sin(t * 0.9 + ph))
        blit(c, v.glow(26, C['violet'] if i % 2 else C['blue']), x, y, a * 0.4, 'add')
        blit(c, v, x, y, a)
    hp = smoothstep(0.0, T_HIT, t)
    hs = lerp(0.58, 1.0, ease_in_out_cubic(hp)) * 0.92 * zoom
    if t > T_HIT:
        dt = t - T_HIT
        hs *= 1 + 0.05 * math.exp(-dt * 4) * math.sin(dt * 28)
    hv = SPR['hero'].scaled(hs)
    blit(c, hv.glow(40, C['blue']), hc[0], hc[1], 0.3 + 0.35 * beat(t, 1.0), 'add')
    blit(c, hv, hc[0], hc[1], 1.0)
    if t >= T_HIT:
        dt = t - T_HIT
        c += C['ice'] * (math.exp(-dt * 6.0) * 0.6)
        R = Layer(); q = clamp01(dt / 1.1)
        R.circle(hc[0], hc[1], 120 + 900 * q, outline=int(255 * (1 - q) ** 2), w=3); R.finish(c, C['ice'], 1.0, glow=6)
        if dt < 1.3:
            light_sweep(c, hv, hc[0], hc[1], lerp(-200, hv.w + 200, dt / 1.3), C['ice'], 0.6, 80)
    draw_text(c, 'ASUS EXPERTCENTER', 960, 128, smoothstep(3.0, 3.6, t) * 0.85, 'mono_med', 22, C['blue'], align='center', tracking=10)
    kinetic_text(c, 'PN64', 960, 215, t, 3.1, stagger=0.09, dur=0.7, size=150, fname='extrabold', color=C['white'], tracking=4, dy=46, blur=14, glow=C['violet'], glow_gain=0.5, scale_from=1.25)
    kinetic_text(c, 'PEQUEÑA POR FUERA · POTENTE POR DENTRO', 960, 890, t, 3.9, stagger=0.02, dur=0.5, size=28, fname='mono_med', color=C['ice'], tracking=6, dy=16, blur=6, scale_from=1.0)
    items = [('CORE 12.ª GEN', 'cpu'), ('16 GB DDR5', 'ram'), ('INTEL UHD', 'gpu'), ('SSD 480 GB', 'ssd')]
    cta = s.get('cta_t', 7.6) + 0.5          # let the spec strip breathe before the CTA replaces it
    strip = 1 - smoothstep(cta - 0.4, cta, t)
    for k, (lab, kind) in enumerate(items):
        q = clamp01((t - 4.3 - 0.22 * k) / 0.5)
        if q <= 0 or strip <= 0.01:
            continue
        e = ease_out_back(q) * strip; x = 960 + (k - 1.5) * 300; y = 966
        L = Layer()
        if kind in ('cpu', 'gpu'):
            L.rect(x - 72, y - 14, x - 44, y + 14, outline=255, w=2, radius=3); L.rect(x - 64, y - 6, x - 52, y + 6, outline=255, w=1)
        elif kind == 'ram':
            L.rect(x - 74, y - 8, x - 42, y + 8, outline=255, w=2); L.line([(x - 74, y + 13), (x - 42, y + 13)], 2)
        else:
            L.rect(x - 74, y - 12, x - 42, y + 12, outline=255, w=2, radius=2); L.circle(x - 66, y + 4, 2)
        L.finish(c, C['cyan'], 0.9 * e, glow=3, glow_gain=0.6)
        draw_text(c, lab, x - 30, y, e, 'mono_med', 17, C['ice'], tracking=2)
    # YouTube CTA: replaces the spec strip when the narration says "Suscríbete" (cta_t from timeline.json)
    qc = smoothstep(cta, cta + 0.45, t)
    if qc > 0:
        pulse = 1 + 0.035 * beat(t, 1.0)
        pw, phh, py = 480 * pulse, 62 * pulse, 986
        L = Layer(); L.rect(960 - pw / 2, py - phh / 2, 960 + pw / 2, py + phh / 2, fill=int(40 * qc), outline=255, w=2, radius=31)
        bx = 960 - pw / 2 + 48
        L.poly([(bx - 15, py + 8), (bx - 11, py - 7), (bx - 5, py - 15), (bx + 5, py - 15), (bx + 11, py - 7), (bx + 15, py + 8)], fill=None, outline=255, w=2)
        L.line([(bx - 18, py + 9), (bx + 18, py + 9)], 2); L.circle(bx, py + 16, 3.5)
        L.finish(c, C['cyan'], qc, glow=4, glow_gain=0.5)
        draw_text(c, 'SUSCRÍBETE', 960 - pw / 2 + 86, py - 18, qc, 'bold', 30, C['white'], tracking=4)
        draw_text(c, '¿Qué otro dispositivo abrimos por dentro? Dímelo en los comentarios', 960, 936, qc * 0.85, 'mono', 18, C['ice'], align='center')
    hud(c, hud_alpha(t, s, 1 - smoothstep(2.5, 3.5, t)), 7, 'PN64')
    fade = 1 - smoothstep(dur - 1.4, dur - 0.25, t)
    if fade < 1:
        c *= fade
    return c


FNS = {'hook': scene_hook, 'intro': scene_intro, 'despiece': scene_despiece, 'cpu': scene_cpu, 'ram': scene_ram,
       'gpu': scene_gpu, 'ssd': scene_ssd, 'final': scene_final}
SC = TL['scenes']


def render_frame(t, frame):
    j = 0
    for i, s in enumerate(SC):
        if t >= s['start']:
            j = i
    s = SC[j]; lt = t - s['start']
    STATE['t'] = t; STATE['total'] = TL['total']
    if s.get('cut') and lt < TR:
        # hard smash-cut (cold open -> intro): flash + decaying punch-in instead of a crossfade
        STATE['kick'] = 1 + 0.06 * math.exp(-lt * 8)
        c = FNS[s['name']](lt, s)
        c += C['ice'] * (0.55 * math.exp(-lt * 9))
        return post(c, frame)
    if j > 0 and lt < TR:
        m = clamp01(lt / TR); sm = m * m * (3 - 2 * m)
        STATE['kick'] = 1 + 0.05 * math.sin(math.pi * m)
        A = FNS[SC[j - 1]['name']](t - SC[j - 1]['start'], SC[j - 1])
        B = FNS[s['name']](lt, s)
        c = A * (1 - sm) + B * sm
        c += C['ice'] * (math.sin(math.pi * m) ** 2 * 0.4)
        return post(c, frame)
    STATE['kick'] = 1.0
    return post(FNS[s['name']](lt, s), frame)
