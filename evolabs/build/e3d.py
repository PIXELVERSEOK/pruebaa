"""Software 3D for isometric motion graphics: orthographic camera, meshes with per-face colour /
alpha / emissive / specular, z-buffered rasteriser (opaque pass + sorted translucent pass),
2x supersampling, and 2D projection helpers for neon overlays (edges, dashed paths, pulses)."""
import math
import numpy as np
from PIL import Image


# ----------------------------------------------------------------------------- meshes
class Mesh:
    def __init__(self, V, F, C, A=None, E=None, S=None, rim=0.0):
        self.V = np.asarray(V, np.float32)
        self.F = np.asarray(F, np.int32)
        m = len(self.F)
        C = np.asarray(C, np.float32)
        self.C = np.tile(C, (m, 1)) if C.ndim == 1 else C
        self.A = np.ones(m, np.float32) if A is None else np.asarray(A, np.float32)
        self.E = np.zeros(m, np.float32) if E is None else np.asarray(E, np.float32)
        self.S = np.full(m, 0.5, np.float32) if S is None else np.asarray(S, np.float32)
        self.rim = float(rim)

    def translated(self, x, y, z):
        return Mesh(self.V + np.array((x, y, z), np.float32), self.F, self.C, self.A, self.E, self.S, self.rim)

    def rotated_y(self, ang):
        c, s = math.cos(ang), math.sin(ang)
        R = np.array(((c, 0, s), (0, 1, 0), (-s, 0, c)), np.float32)
        return Mesh(self.V @ R.T, self.F, self.C, self.A, self.E, self.S, self.rim)


def merge(meshes):
    V, F, C, A, E, S = [], [], [], [], [], []
    off = 0
    for m in meshes:
        V.append(m.V); F.append(m.F + off); C.append(m.C); A.append(m.A); E.append(m.E); S.append(m.S)
        off += len(m.V)
    return Mesh(np.vstack(V), np.vstack(F), np.vstack(C), np.concatenate(A), np.concatenate(E), np.concatenate(S), max(m.rim for m in meshes))


def box(sx, sy, sz, color, center=(0, 0, 0), alpha=1.0, emissive=0.0, spec=0.5, top=None, side=None, rim=0.0):
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    cx, cy, cz = center
    V = np.array([(cx - hx, cy - hy, cz - hz), (cx + hx, cy - hy, cz - hz), (cx + hx, cy + hy, cz - hz), (cx - hx, cy + hy, cz - hz),
                  (cx - hx, cy - hy, cz + hz), (cx + hx, cy - hy, cz + hz), (cx + hx, cy + hy, cz + hz), (cx - hx, cy + hy, cz + hz)], np.float32)
    F = np.array([(0, 1, 2), (0, 2, 3),      # -z
                  (5, 4, 7), (5, 7, 6),      # +z
                  (4, 0, 3), (4, 3, 7),      # -x
                  (1, 5, 6), (1, 6, 2),      # +x
                  (3, 2, 6), (3, 6, 7),      # +y
                  (4, 5, 1), (4, 1, 0)], np.int32)  # -y
    top = color if top is None else top
    side = color if side is None else side
    C = np.array([side, side, side, side, side, side, side, side, top, top, side, side], np.float32)
    return Mesh(V, F, C, np.full(12, alpha, np.float32), np.full(12, emissive, np.float32), np.full(12, spec, np.float32), rim)


def rounded_rect_outline(sx, sz, r, seg=6):
    """CCW outline (looking from +y) of a rounded rectangle centred at origin, in the x/z plane."""
    pts = []
    hx, hz = sx / 2 - r, sz / 2 - r
    corners = [(hx, hz, 0), (-hx, hz, 90), (-hx, -hz, 180), (hx, -hz, 270)]
    for (cx, cz, a0) in corners:
        for k in range(seg + 1):
            a = math.radians(a0 + 90 * k / seg)
            pts.append((cx + r * math.cos(a), cz + r * math.sin(a)))
    return pts


def rounded_slab(sx, sz, h, r, color, center=(0, 0, 0), alpha=0.35, emissive=0.0, spec=0.9, rim=0.6, side_alpha=None, seg=6):
    """Glass slab: rounded-rectangle prism centred at `center`, thickness h along y. Top face slightly brighter."""
    outline = rounded_rect_outline(sx, sz, r, seg)
    n = len(outline)
    cx, cy, cz = center
    top = [(x + cx, cy + h / 2, z + cz) for x, z in outline]
    bot = [(x + cx, cy - h / 2, z + cz) for x, z in outline]
    V = top + bot + [(cx, cy + h / 2, cz), (cx, cy - h / 2, cz)]
    ct, cb = 2 * n, 2 * n + 1
    top_f, bot_f, side_f = [], [], []
    for i in range(n):
        j = (i + 1) % n
        top_f.append((ct, j, i))            # top fan
        bot_f.append((cb, n + i, n + j))    # bottom fan
        side_f.append((i, n + i, n + j))    # side quads
        side_f.append((i, n + j, j))
    F = np.array(top_f + bot_f + side_f, np.int32)
    m = len(F)
    C = np.array(color, np.float32)
    cols = np.tile(C, (m, 1))
    cols[:2 * n] *= 1.25                # top & bottom brighter
    sa = alpha if side_alpha is None else side_alpha
    A = np.concatenate([np.full(2 * n, alpha, np.float32), np.full(2 * n, sa, np.float32)])
    return Mesh(np.array(V, np.float32), F, cols, A, np.full(m, emissive, np.float32), np.full(m, spec, np.float32), rim)


def cylinder(radius, h, color, center=(0, 0, 0), seg=28, alpha=1.0, emissive=0.0, spec=0.8, cap=None, rim=0.0):
    cx, cy, cz = center
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    ring = np.c_[cx + radius * np.cos(ang), cz + radius * np.sin(ang)]
    V = [(x, cy + h / 2, z) for x, z in ring] + [(x, cy - h / 2, z) for x, z in ring] + [(cx, cy + h / 2, cz), (cx, cy - h / 2, cz)]
    F = []
    for i in range(seg):
        j = (i + 1) % seg
        F.append((i, j, seg + j)); F.append((i, seg + j, seg + i))     # side
        F.append((2 * seg, j, i))                                       # top cap (+y)
        F.append((2 * seg + 1, seg + i, seg + j))                       # bottom cap
    F = np.array(F, np.int32)
    m = len(F)
    capc = color if cap is None else cap
    C = np.tile(np.array(color, np.float32), (m, 1))
    C[1::4] = capc; C[3::4] = capc
    return Mesh(np.array(V, np.float32), F, C, np.full(m, alpha, np.float32), np.full(m, emissive, np.float32), np.full(m, spec, np.float32), rim)


def ring(radius_in, radius_out, color, center=(0, 0, 0), seg=36, emissive=1.0):
    """Flat glowing annulus (neon edge) lying in the x/z plane."""
    cx, cy, cz = center
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    V = [(cx + radius_out * np.cos(a), cy, cz + radius_out * np.sin(a)) for a in ang] + \
        [(cx + radius_in * np.cos(a), cy, cz + radius_in * np.sin(a)) for a in ang]
    F = []
    for i in range(seg):
        j = (i + 1) % seg
        F.append((seg + i, seg + j, j)); F.append((seg + i, j, i))
    F = np.array(F, np.int32)
    return Mesh(np.array(V, np.float32), F, np.array(color, np.float32), np.ones(len(F), np.float32), np.full(len(F), emissive, np.float32), np.zeros(len(F), np.float32))


# ----------------------------------------------------------------------------- camera
class Camera:
    """Orthographic camera. az/el in degrees, zoom = px per world unit (at scale 1)."""

    def __init__(self, target, az, el, zoom, W, H):
        self.target = np.array(target, np.float32)
        az, el = math.radians(az), math.radians(el)
        self.e = np.array((math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)), np.float32)
        r = np.array((self.e[2], 0.0, -self.e[0]), np.float32); r /= np.linalg.norm(r)
        self.right = r
        self.up = np.cross(self.e, r)
        self.zoom = zoom; self.W = W; self.H = H

    def project(self, P, scale=1.0):
        P = np.asarray(P, np.float32).reshape(-1, 3) - self.target
        x = P @ self.right; y = P @ self.up; z = P @ self.e
        return np.c_[self.W * scale / 2 + x * self.zoom * scale, self.H * scale / 2 - y * self.zoom * scale, z]


# ----------------------------------------------------------------------------- rasteriser
LIGHTS = (np.array((-0.45, 0.85, 0.35), np.float32), np.array((0.6, 0.3, -0.7), np.float32))


def shade(mesh, cam, rim_color=(0.35, 0.75, 1.0)):
    V, F = mesh.V, mesh.F
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
    facing = n @ cam.e
    # translucent glass is double sided: flip normals that face away
    n2 = np.where((facing < 0)[:, None], -n, n)
    f2 = np.abs(facing)
    lam = np.clip(n2 @ LIGHTS[0], 0, 1); lam2 = np.clip(n2 @ LIGHTS[1], 0, 1)
    half = LIGHTS[0] + cam.e; half /= np.linalg.norm(half)
    spec = np.clip(n2 @ half, 0, 1) ** 36
    rim = (1 - f2) ** 3 * mesh.rim
    col = mesh.C * (0.22 + 0.62 * lam + 0.30 * lam2)[:, None] + spec[:, None] * mesh.S[:, None] * 0.9 + rim[:, None] * np.array(rim_color, np.float32) + mesh.C * mesh.E[:, None]
    return n, facing, np.clip(col, 0, 4)


def render(meshes, cam, W, H, ss=2, rim_color=(0.35, 0.75, 1.0)):
    """Returns float32 RGBA (H, W, 4) premultiplied layer of the 3D scene (transparent background)."""
    Ws, Hs = W * ss, H * ss
    zbuf = np.full((Hs, Ws), -np.inf, np.float32)
    img = np.zeros((Hs, Ws, 3), np.float32)
    cov = np.zeros((Hs, Ws), np.float32)
    opaque, trans = [], []
    for m in meshes:
        n, facing, col = shade(m, cam, rim_color)
        sx, sy, depth = cam.project(m.V, ss).T
        cen_d = depth[m.F].mean(1)
        for i, f in enumerate(m.F):
            if facing[i] <= 0.0 and m.A[i] >= 0.999:
                continue
            (trans if m.A[i] < 0.999 else opaque).append((cen_d[i], sx[f], sy[f], depth[f], col[i], m.A[i]))
    for _, sx, sy, d, c, a in opaque:
        _tri(img, cov, zbuf, sx, sy, d, c, a, write=True)
    for _, sx, sy, d, c, a in sorted(trans, key=lambda t: t[0]):
        _tri(img, cov, zbuf, sx, sy, d, c, a, write=False)
    rgba = np.dstack([img, np.clip(cov, 0, 1)])
    if ss > 1:
        rgba = rgba.reshape(H, ss, W, ss, 4).mean(axis=(1, 3))
    return rgba.astype(np.float32)


def _tri(img, cov, zbuf, sx, sy, d, c, a, write):
    x0 = max(0, int(np.floor(sx.min()))); x1 = min(img.shape[1], int(np.ceil(sx.max())) + 1)
    y0 = max(0, int(np.floor(sy.min()))); y1 = min(img.shape[0], int(np.ceil(sy.max())) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    xs = np.arange(x0, x1, dtype=np.float32)[None, :] + 0.5
    ys = np.arange(y0, y1, dtype=np.float32)[:, None] + 0.5
    (ax, ay), (bx, by), (cx, cy) = (sx[0], sy[0]), (sx[1], sy[1]), (sx[2], sy[2])
    det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    if abs(det) < 1e-9:
        return
    l0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / det
    l1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / det
    l2 = 1 - l0 - l1
    inside = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
    if not inside.any():
        return
    z = l0 * d[0] + l1 * d[1] + l2 * d[2]
    sub_z = zbuf[y0:y1, x0:x1]
    m = inside & (z > sub_z - 1e-4)
    if not m.any():
        return
    if write:
        sub_z[m] = z[m]
    sub = img[y0:y1, x0:x1]
    alpha = a * m
    sub *= (1 - alpha)[..., None]
    sub += c[None, None, :] * alpha[..., None]
    cov[y0:y1, x0:x1] = np.maximum(cov[y0:y1, x0:x1], alpha)


def blit_rgba(canvas, rgba, alpha=1.0):
    a = rgba[..., 3:4] * alpha
    canvas *= (1 - a)
    canvas += rgba[..., :3] * alpha
