"""Procedural soundtrack + SFX synced to timeline.json, mixed with the narration -> audio/mix.wav"""
import os, json, math, wave
import numpy as np
from scipy import signal

BUILD = os.path.dirname(os.path.abspath(__file__))
AUD = os.path.join(BUILD, 'audio')
TL = json.load(open(os.path.join(BUILD, 'timeline.json')))
SR = 48000
SC = {s['name']: s for s in TL['scenes']}
TOTAL = TL['total']
N = int(math.ceil(TOTAL * SR)) + SR // 2
BPM = 120.0
BEAT = 60.0 / BPM


def place(buf, x, t0, gain=1.0):
    i0 = int(round(t0 * SR))
    if i0 >= N or i0 < 0:
        return
    x = x[:N - i0]
    buf[i0:i0 + len(x)] += x * gain


def filt(x, kind, f, order=2):
    if kind == 'low':
        sos = signal.butter(order, f, 'low', fs=SR, output='sos')
    elif kind == 'high':
        sos = signal.butter(order, f, 'high', fs=SR, output='sos')
    else:
        sos = signal.butter(order, f, 'band', fs=SR, output='sos')
    return signal.sosfilt(sos, x).astype(np.float32)


def norm(x, peak=1.0):
    m = np.abs(x).max()
    return x * (peak / m) if m > 1e-9 else x


def rms_norm(x, target):
    r = np.sqrt(np.mean(x ** 2)) + 1e-9
    return x * (target / r)


def swept_noise(dur, f0, f1, bands=7, q=1.4, seed=0):
    n = int(dur * SR)
    x = np.random.default_rng(seed).standard_normal(n).astype(np.float32)
    out = np.zeros(n, np.float32); tt = np.linspace(0, 1, n)
    for i in range(bands):
        f = f0 * (f1 / f0) ** (i / (bands - 1))
        lo, hi = max(20, f / q), min(SR / 2 - 200, f * q)
        sos = signal.butter(2, [lo, hi], 'band', fs=SR, output='sos')
        out += signal.sosfilt(sos, x) * np.exp(-((tt - i / (bands - 1)) / 0.2) ** 2)
    return out / math.sqrt(bands)


def reverb(x, wet=0.3):
    y = np.zeros_like(x)
    for D, g in ((0.0297, 0.78), (0.0371, 0.76), (0.0411, 0.75), (0.0437, 0.73)):
        d = int(D * SR); a = np.zeros(d + 1); a[0] = 1; a[-1] = -g
        y += signal.lfilter([1.0], a, x)
    y /= 4
    for D, g in ((0.005, 0.5), (0.0017, 0.5)):
        d = int(D * SR); b = np.zeros(d + 1); b[0] = -g; b[-1] = 1; a = np.zeros(d + 1); a[0] = 1; a[-1] = -g
        y = signal.lfilter(b, a, y)
    return ((1 - wet) * x + wet * y).astype(np.float32)


# ----------------------------------------------------------------------------- instruments
def kick(dur=0.5):
    n = int(dur * SR); t = np.arange(n) / SR
    f = 46 + 120 * np.exp(-t * 30)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 7)
    click = np.random.default_rng(0).standard_normal(n) * np.exp(-t * 220) * 0.3
    return norm(body + click, 0.95)


def bass_note(f, dur=0.24):
    n = int(dur * SR); t = np.arange(n) / SR
    x = signal.sawtooth(2 * np.pi * f * t).astype(np.float32) * 0.7 + np.sin(2 * np.pi * f * t) * 0.5
    x = filt(x, 'low', 260, 2)
    env = np.minimum(1, t / 0.006) * np.exp(-t * 9)
    return (x * env).astype(np.float32)


def pad_chord(freqs, dur, side=0):
    n = int(dur * SR); t = np.arange(n) / SR
    x = np.zeros(n, np.float32)
    for f in freqs:
        det = -7 if side <= 0 else 7
        fd = f * 2 ** (det / 1200)
        ph = np.random.default_rng(int(f * 7) + side + 3).uniform(0, 6.28)
        x += signal.sawtooth(2 * np.pi * fd * t + ph).astype(np.float32)
        x += 0.5 * np.sin(2 * np.pi * fd * t + ph * 0.5)
    x = filt(x, 'low', 620, 2)
    env = np.clip(np.minimum(t / 1.3, (dur - t) / 1.5), 0, 1)
    return (x * env / (len(freqs) * 1.5)).astype(np.float32)


def pluck(f, dur=0.28):
    n = int(dur * SR); t = np.arange(n) / SR
    x = np.sin(2 * np.pi * f * t) + 0.45 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t * 12) + 0.2 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-t * 20)
    return (x * np.exp(-t * 11) * np.minimum(1, t / 0.004)).astype(np.float32)


def hat(dur=0.05, open_=False):
    n = int(dur * SR); t = np.arange(n) / SR
    x = filt(np.random.default_rng(int(dur * 1000) + 1).standard_normal(n).astype(np.float32), 'high', 6500, 2)
    return (x * np.exp(-t * (14 if open_ else 70))).astype(np.float32)


def clap():
    n = int(0.3 * SR); t = np.arange(n) / SR
    x = filt(np.random.default_rng(5).standard_normal(n).astype(np.float32), 'band', [1100, 3200], 2)
    env = np.zeros(n)
    for k, d in enumerate((0.0, 0.011, 0.023)):
        env += np.where(t >= d, np.exp(-(t - d) * 90), 0) * (0.6 + 0.2 * k)
    env += np.where(t >= 0.03, np.exp(-(t - 0.03) * 16), 0) * 0.7
    return norm(x * env, 0.6)


def impact():
    n = int(1.6 * SR); t = np.arange(n) / SR
    f = 28 + 50 * np.exp(-t * 9)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 2.6)
    burst = filt(np.random.default_rng(9).standard_normal(n).astype(np.float32), 'low', 420, 2) * np.exp(-t * 9)
    return norm(body + burst * 0.6, 1.0)


def riser(dur):
    n = int(dur * SR); t = np.arange(n) / SR
    nz = swept_noise(dur, 300, 7000, 8, 1.3, 11)
    f = 90 * (880 / 90) ** (t / dur)
    tone = np.sin(2 * np.pi * np.cumsum(f) / SR) * 0.35
    env = (t / dur) ** 2.2
    return norm((nz + tone) * env, 0.8)


def whoosh(dur=0.8):
    n = int(dur * SR); t = np.arange(n) / SR
    nz = swept_noise(dur, 350, 3200, 7, 1.1, 3)
    env = np.exp(-((t - dur * 0.58) / (dur * 0.22)) ** 2)
    return norm(nz * env, 0.55)


def blip(f0=900, f1=1500, dur=0.07):
    n = int(dur * SR); t = np.arange(n) / SR
    f = f0 + (f1 - f0) * (t / dur)
    return norm(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 45), 0.35)


def thud():
    n = int(0.22 * SR); t = np.arange(n) / SR
    f = 190 * np.exp(-t * 14) + 60
    return norm(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 18), 0.5)


def power_up(dur=0.7):
    n = int(dur * SR); t = np.arange(n) / SR
    f = 160 * (6.5) ** (t / dur)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.3 * np.sin(2 * np.pi * np.cumsum(f * 2) / SR)
    return norm(x * np.minimum(1, t / 0.05) * np.exp(-t * 3.5), 0.45)


def scan_snd(dur=1.8):
    n = int(dur * SR); t = np.arange(n) / SR
    nz = swept_noise(dur, 700, 4500, 6, 2.0, 21)
    trem = 0.6 + 0.4 * np.sin(2 * np.pi * 9 * t)
    env = np.sin(np.pi * t / dur) ** 0.5
    return norm(nz * trem * env, 0.3)


def crackle(dur=2.0, density=600, seed=4):
    n = int(dur * SR)
    x = np.zeros(n, np.float32)
    idx = np.random.default_rng(seed).integers(0, n - 400, density)
    amp = np.random.default_rng(seed + 1).uniform(0.2, 1.0, density).astype(np.float32)
    t = np.arange(400) / SR
    for i, a in zip(idx, amp):
        x[i:i + 400] += (np.random.default_rng(int(i)).standard_normal(400) * np.exp(-t * 300) * a).astype(np.float32)
    return norm(filt(x, 'band', [1800, 6500], 2), 0.35)


def shimmer(dur=1.6):
    n = int(dur * SR); t = np.arange(n) / SR
    x = sum(np.sin(2 * np.pi * f * t + i) * np.exp(-t * (2.5 + i * 0.7)) for i, f in enumerate((1760, 2637, 3520, 4400)))
    return norm(x.astype(np.float32), 0.3)


def chord_stab(freqs, dur=2.5):
    n = int(dur * SR); t = np.arange(n) / SR
    x = np.zeros(n, np.float32)
    for f in freqs:
        x += signal.sawtooth(2 * np.pi * f * t).astype(np.float32) + 0.6 * np.sin(2 * np.pi * f * 0.5 * t)
    x = filt(x, 'low', 1800, 2)
    env = np.minimum(1, t / 0.01) * np.exp(-t * 1.6)
    return norm(x * env, 0.5)


# ----------------------------------------------------------------------------- composition
NOTE = lambda midi: 440.0 * 2 ** ((midi - 69) / 12)
Dm = [NOTE(50), NOTE(53), NOTE(57)]
Bb = [NOTE(46), NOTE(50), NOTE(53)]
F = [NOTE(53), NOTE(57), NOTE(60)]
Cm7 = [NOTE(48), NOTE(52), NOTE(55)]
PROG = [(Dm, 38), (Bb, 34), (F, 41), (Cm7, 36)]


def build_music():
    hits = [SC['despiece']['start'] + 0.55, SC['final']['start'] + 2.1]
    h0, h1 = hits
    drums_end = SC['final']['start']
    L = np.zeros(N, np.float32); R = np.zeros(N, np.float32)
    mono = np.zeros(N, np.float32)
    bar = 4.0
    k0 = kick(); bn_cache = {}
    t0 = 0.0; ci = 0
    while t0 < TOTAL:
        chord, root = PROG[ci % 4]
        pl = rms_norm(pad_chord(chord, bar + 1.4, -1), 0.05); pr = rms_norm(pad_chord(chord, bar + 1.4, +1), 0.05)
        place(L, pl, t0); place(R, pr, t0)
        if h0 <= t0 < drums_end or h1 <= t0 < h1 + 4.0:
            for e in range(8):
                tt = t0 + e * BEAT / 2
                if not (h0 <= tt < drums_end or h1 <= tt < h1 + 4.0):
                    continue
                midi = root + (12 if e in (3, 6) else 0)
                if midi not in bn_cache:
                    bn_cache[midi] = bass_note(NOTE(midi))
                place(mono, bn_cache[midi], tt, 1.0)
        if SC['ram']['start'] - 0.5 <= t0 < drums_end:
            tones = [chord[0], chord[1], chord[2], chord[0] * 2, chord[2], chord[1]]
            for s16 in range(16):
                tt = t0 + s16 * BEAT / 4
                f = tones[(s16 + ci) % 6] * (2 if (s16 // 6) % 2 else 1)
                p = rms_norm(pluck(f), 0.035)
                side = R if (s16 % 2) else L
                place(side, p, tt)
                place(L if side is R else R, p * 0.45, tt + 3 * BEAT / 8)
        ci += 1; t0 += bar
    kt_all = []
    kt = math.ceil(h0 / BEAT) * BEAT
    while kt < drums_end:
        kt_all.append(kt); kt += BEAT
    kt = math.ceil(h1 / BEAT) * BEAT
    while kt < h1 + 4.0:
        kt_all.append(kt); kt += BEAT
    cl = clap(); hc = hat(); ho = hat(0.22, True)
    kt = math.ceil(SC['cpu']['start'] / BEAT) * BEAT
    while kt < drums_end:
        beat_idx = int(round((kt - h0) / BEAT))
        if beat_idx % 2 == 1:
            place(mono, cl, kt, 0.55)
        for q in range(4):
            tt = kt + q * BEAT / 4
            if tt >= drums_end:
                break
            place(mono, hc if q % 2 else hat(0.04), tt, 0.5 if q % 2 else 0.3)
        if beat_idx % 8 == 7:
            place(mono, ho, kt + BEAT * 0.5, 0.35)
        kt += BEAT
    sub = np.sin(2 * np.pi * np.arange(int(1.2 * SR)) / SR * 55) * np.exp(-np.arange(int(1.2 * SR)) / SR * 3)
    sub = norm(sub.astype(np.float32), 0.5)
    ti = SC['intro']['start']
    tt = ti
    while tt < h0 - 0.5:
        place(mono, sub, tt); tt += 2.0
    tt = ti + 3.4
    while tt < h0 - 1.0:
        place(mono, k0, tt, 0.45); tt += 1.0
    duck = np.ones(N, np.float32)
    for tk in kt_all:
        i0 = int(tk * SR); n = int(0.42 * SR)
        if i0 >= N:
            break
        n = min(n, N - i0)
        tt = np.arange(n) / SR
        duck[i0:i0 + n] = np.minimum(duck[i0:i0 + n], 1 - 0.7 * np.exp(-tt / 0.11))
    kicks = np.zeros(N, np.float32)
    for tk in kt_all:
        place(kicks, k0, tk)
    mono_no_kick = mono - kicks
    st_l = rms_norm((L + mono_no_kick) * duck + kicks, 0.09)
    st_r = rms_norm((R + mono_no_kick) * duck + kicks, 0.09)
    return st_l, st_r


def build_sfx():
    sfx = np.zeros(N, np.float32)
    for s in TL['scenes'][1:]:
        place(sfx, whoosh(0.9), s['start'] - 0.9 * 0.58, 0.8)
    ti = SC['intro']['start']
    place(sfx, impact(), 0.02, 0.8)                      # cold-open hit
    place(sfx, blip(500, 900, 0.08), 0.12, 0.5)
    place(sfx, riser(1.1), ti - 1.1, 0.75)               # riser into the smash cut
    n3 = int(3.0 * SR)
    place(sfx, filt(np.random.default_rng(1).standard_normal(n3).astype(np.float32), 'low', 120, 2)
          * np.linspace(0, 1, n3) ** 2 * np.linspace(1, 0.2, n3), ti - 0.3, 2.5)
    place(sfx, power_up(0.8), ti + 0.3, 0.7)
    place(sfx, shimmer(1.8), ti + 1.6, 0.8)
    place(sfx, blip(700, 1100, 0.09), ti + 2.6, 0.6)
    place(sfx, riser(1.0), SC['despiece']['start'] - 0.3, 0.8)
    h0 = SC['despiece']['start'] + 0.55
    place(sfx, impact(), h0, 0.9)
    for i in range(4):
        place(sfx, thud(), h0 + 0.14 * i + 1.3, 0.7)
        place(sfx, blip(1200, 1800, 0.05), h0 + 0.14 * i + 1.35, 0.35)
    for nm in ('cpu', 'ram', 'gpu', 'ssd', 'final'):
        place(sfx, blip(800, 1300, 0.06), SC[nm]['start'] + 0.3, 0.4)
    for t0 in (0.6, 1.5):
        place(sfx, thud(), SC['ram']['start'] + t0 + 0.9, 0.8)
        place(sfx, blip(1500, 900, 0.05), SC['ram']['start'] + t0 + 0.9, 0.5)
    place(sfx, power_up(0.6), SC['gpu']['start'] + 1.6, 0.5)
    for k in range(4):
        place(sfx, blip(1000 + 120 * k, 1500 + 120 * k, 0.06), SC['gpu']['start'] + 5.4 + 0.25 * k, 0.45)
    for t0 in (1.0, 5.2):
        place(sfx, scan_snd(1.8), SC['ssd']['start'] + t0, 0.7)
    place(sfx, crackle(2.0, 700, 4), SC['ssd']['start'] + 3.0, 0.6)
    place(sfx, crackle(2.0, 500, 6), SC['ssd']['start'] + 5.4, 0.5)
    h1 = SC['final']['start'] + 2.1
    place(sfx, riser(2.2), h1 - 2.2, 0.9)
    place(sfx, impact(), h1, 1.0)
    place(sfx, shimmer(2.0), h1 + 0.3, 0.7)
    place(sfx, chord_stab([NOTE(62), NOTE(65), NOTE(69), NOTE(74)], 3.0), SC['final']['start'] + 3.1, 0.55)
    for k in range(4):
        place(sfx, blip(900 + 100 * k, 1400 + 100 * k, 0.06), SC['final']['start'] + 4.6 + 0.25 * k, 0.45)
    place(sfx, blip(900, 1500, 0.08), SC['final']['start'] + SC['final'].get('cta_t', 7.6), 0.45)   # CTA blip
    return sfx


def voice_chain(x):
    """Narration processing: HPF, presence lift, de-esser, feed-forward compressor (3:1), steady level."""
    x = filt(x, 'high', 90, 2)
    x = x + 0.35 * filt(x, 'band', [2400, 5200], 2)                      # presence / intelligibility
    sib = filt(x, 'band', [5500, 9500], 2)
    att = np.exp(-1 / (0.004 * SR)); env = signal.lfilter([1 - att], [1, -att], np.abs(sib)).astype(np.float32)
    thr = np.percentile(env, 95) + 1e-6
    red = np.clip(env - thr, 0, None) / thr
    x = x - sib * np.clip(2.5 * red, 0, 0.7)
    # compressor
    ea = np.exp(-1 / (0.004 * SR)); er = np.exp(-1 / (0.13 * SR))
    e = np.maximum(signal.lfilter([1 - ea], [1, -ea], np.abs(x)), signal.lfilter([1 - er], [1, -er], np.abs(x)))
    env_db = 20 * np.log10(e + 1e-6); thr_db = -20.0; ratio = 3.0
    gr = np.maximum(env_db - thr_db, 0) * (1 - 1 / ratio)
    g = (10 ** (-gr / 20)).astype(np.float32)
    g = signal.lfilter([1 - er], [1, -er], g).astype(np.float32)       # gain smoothing
    x = x * g
    return rms_norm(x, 0.125).astype(np.float32)                        # -18 dBFS RMS


def build_narration():
    voc = np.zeros(N, np.float32)
    for s in TL['scenes']:
        if 'narr' not in s:
            continue
        p = os.path.join(AUD, f'narr_{s["narr"]:02d}_trim.wav')
        with wave.open(p) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        place(voc, voice_chain(x), s['narr_start'])
    a = np.abs(voc)
    att = np.exp(-1 / (0.02 * SR)); rel = np.exp(-1 / (0.35 * SR))
    e_fast = signal.lfilter([1 - att], [1, -att], a).astype(np.float32)
    e_slow = signal.lfilter([1 - rel], [1, -rel], a).astype(np.float32)
    env = np.clip(np.maximum(e_fast, e_slow) / 0.06, 0, 1)
    return voc, env


def main():
    mL, mR = build_music()
    sfx = reverb(build_sfx(), 0.22)
    voc, denv = build_narration()
    voc = voc * (0.92 / (np.abs(voc).max() + 1e-9))
    duck = 1 - 0.62 * denv
    t = np.arange(N) / SR
    master_fade = np.clip((TOTAL - t) / 1.6, 0, 1)
    music_fade_in = np.clip(t / 1.5, 0, 1)
    L = mL * duck * music_fade_in * 0.85 + sfx * 0.8 + voc
    R = mR * duck * music_fade_in * 0.85 + sfx * 0.8 + voc
    L *= master_fade; R *= master_fade
    peak = max(np.abs(L).max(), np.abs(R).max())
    g = 0.90 / peak
    L *= g; R *= g
    L = np.tanh(L * 1.05) / math.tanh(1.05); R = np.tanh(R * 1.05) / math.tanh(1.05)
    out = np.stack([L, R], 1)[:int(TOTAL * SR)]
    with wave.open(os.path.join(AUD, 'mix.wav'), 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(out, -1, 1) * 32767).astype(np.int16).tobytes())
    print(f'mix.wav written: {len(out) / SR:.2f}s  peak {np.abs(out).max():.3f}  voc peak {np.abs(voc).max():.2f}')


if __name__ == '__main__':
    main()
