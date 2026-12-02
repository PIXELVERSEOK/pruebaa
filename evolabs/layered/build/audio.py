"""Soundtrack for the layered-architecture explainer: ambient electronic bed (detuned pads, sub pulse,
airy texture, soft arpeggio), soft whooshes / UI blips synced to timeline.json events, Spanish VO,
ducking, -> audio/mix.wav ; then loudness master (-14 LUFS, lookahead limiter) -> audio/mix_master.wav"""
import os, json, math, re, wave, subprocess
import numpy as np
from scipy import signal
import imageio_ffmpeg

HERE = os.path.dirname(os.path.abspath(__file__))
AUD = os.path.join(HERE, 'audio')
TL = json.load(open(os.path.join(HERE, 'timeline.json')))
EV = TL['events']; TOTAL = TL['total']
SR = 48000
N = int(math.ceil((TOTAL + 0.5) * SR))
FF = imageio_ffmpeg.get_ffmpeg_exe()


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
def pad(freqs, dur, side, cutoff=700):
    n = int(dur * SR); t = np.arange(n) / SR
    x = np.zeros(n, np.float32)
    for k, f in enumerate(freqs):
        det = (-6 if side < 0 else 6) + 3 * k
        fd = f * 2 ** (det / 1200)
        ph = np.random.default_rng(int(f * 7) + side + k).uniform(0, 6.28)
        x += signal.sawtooth(2 * np.pi * fd * t + ph).astype(np.float32) * 0.6
        x += 0.6 * np.sin(2 * np.pi * fd * t + ph * 0.5)
    x = filt(x, 'low', cutoff, 2)
    env = np.clip(np.minimum(t / 2.2, (dur - t) / 2.4), 0, 1)
    return (x * env / (len(freqs) * 1.3)).astype(np.float32)


def sub(f, dur=1.6):
    n = int(dur * SR); t = np.arange(n) / SR
    x = np.sin(2 * np.pi * f * t) * np.exp(-t * 2.2) * np.minimum(1, t / 0.02)
    return norm(x.astype(np.float32), 0.6)


def pluck(f, dur=1.4):
    n = int(dur * SR); t = np.arange(n) / SR
    x = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t * 6) + 0.15 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-t * 10)
    return (x * np.exp(-t * 3.2) * np.minimum(1, t / 0.004)).astype(np.float32)


def whoosh(dur=1.4, lo=350, hi=2600):
    n = int(dur * SR); t = np.arange(n) / SR
    nz = np.random.default_rng(int(dur * 100) + 3).standard_normal(n).astype(np.float32)
    x = filt(filt(nz, 'low', hi, 2), 'high', lo, 2)
    env = np.exp(-((t - dur * 0.55) / (dur * 0.22)) ** 2)
    return norm(x * env, 0.5)


def riser(dur):
    n = int(dur * SR); t = np.arange(n) / SR
    nz = np.random.default_rng(11).standard_normal(n).astype(np.float32)
    x = filt(nz, 'band', [600, 5000], 2)
    env = (t / dur) ** 2
    return norm(x * env, 0.4)


def blip(f0=1100, f1=1700, dur=0.09):
    n = int(dur * SR); t = np.arange(n) / SR
    f = f0 + (f1 - f0) * (t / dur)
    return norm(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 32), 0.3)


def shimmer(dur=2.4):
    n = int(dur * SR); t = np.arange(n) / SR
    x = sum(np.sin(2 * np.pi * f * t + i) * np.exp(-t * (1.6 + i * 0.5)) for i, f in enumerate((1318, 1975, 2637, 3296)))
    return norm(x.astype(np.float32), 0.25)


def soft_impact():
    n = int(2.0 * SR); t = np.arange(n) / SR
    f = 42 + 30 * np.exp(-t * 6)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 1.8)
    burst = filt(np.random.default_rng(5).standard_normal(n).astype(np.float32), 'low', 300, 2) * np.exp(-t * 6)
    return norm(body + 0.4 * burst, 0.7)


# ----------------------------------------------------------------------------- composition
NOTE = lambda midi: 440.0 * 2 ** ((midi - 69) / 12)
CHORDS = [  # (midi notes, sub root midi)
    ([45, 52, 55, 59, 60], 33),   # Am9
    ([41, 48, 52, 57], 29),       # Fmaj7
    ([48, 55, 59, 64], 36),       # Cmaj7
    ([43, 50, 55, 62], 31),       # G6
]


def build_music():
    L = np.zeros(N, np.float32); R = np.zeros(N, np.float32); M = np.zeros(N, np.float32)
    bar = 8.0; t0 = 0.0; ci = 0
    while t0 < TOTAL + 2:
        notes, root = CHORDS[ci % 4]
        freqs = [NOTE(m) for m in notes]
        bright = 600 + 500 * min(1.0, t0 / 30.0)                      # slow opening of the filter
        place(L, rms_norm(pad(freqs, bar + 3.0, -1, bright), 0.05), t0)
        place(R, rms_norm(pad(freqs, bar + 3.0, +1, bright), 0.05), t0)
        tt = t0
        while tt < t0 + bar and tt < TOTAL:
            place(M, sub(NOTE(root) / 2), tt, 0.9); tt += 2.0
        ci += 1; t0 += bar
    # airy texture
    n = N; t = np.arange(n) / SR
    air = filt(np.random.default_rng(21).standard_normal(n).astype(np.float32), 'band', [1800, 6500], 2)
    air *= (0.55 + 0.45 * np.sin(2 * np.pi * 0.07 * t)) * np.clip(t / 3.0, 0, 1)
    air = rms_norm(air, 0.012)
    L += air; R += np.roll(air, 900)
    # soft arpeggio on chord tones, from the layers scene onwards
    rng = np.random.default_rng(3)
    tt = 7.5; k = 0
    while tt < TOTAL - 2.5:
        notes, _ = CHORDS[int(tt // bar) % 4]
        m = notes[k % len(notes)] + 12 * (1 if k % 7 == 3 else 0)
        p = rms_norm(pluck(NOTE(m)), 0.03 if tt < 17 else 0.045)
        place(L if k % 2 == 0 else R, p, tt); place(R if k % 2 == 0 else L, p * 0.4, tt + 0.012)
        tt += 1.0 if tt < 17 else 0.75; k += 1
    return L + M, R + M


def build_sfx():
    s = np.zeros(N, np.float32)
    place(s, riser(2.4), EV['cube_rise'] - 0.2, 0.5)
    place(s, soft_impact(), EV['cube_rise'] + 2.1, 0.45)
    place(s, shimmer(2.5), EV['cube_rise'] + 2.0, 0.5)
    for key, g in (('L1', 0.5), ('L2', 0.5), ('L3', 0.5)):
        place(s, whoosh(1.3, 300, 2200), EV[key] - 0.3, g)
        place(s, blip(900, 1400, 0.1), EV[key] + 0.5, 0.35)
        place(s, blip(1400, 1000, 0.08), EV[key] + 0.9, 0.2)
    for key in ('M1', 'M2', 'M3'):
        place(s, whoosh(1.1, 400, 3000), EV[key] - 0.2, 0.45)
        place(s, blip(1200, 1900, 0.07), EV[key] + 0.55, 0.3)
    place(s, blip(1000, 1600, 0.08), EV['connect'], 0.3)
    for i in range(3):
        place(s, blip(1300 + 150 * i, 1700 + 150 * i, 0.06), EV['connect'] + 0.2 + 0.15 * i, 0.25)
    place(s, riser(2.2), EV['surge'] - 2.0, 0.35)
    place(s, shimmer(2.6), EV['surge'], 0.55)
    for key in ('sql', 'nosql', 'cloud'):
        place(s, whoosh(1.0, 350, 2600), EV[key] - 0.2, 0.4)
        place(s, blip(1100, 1500, 0.08), EV[key] + 0.5, 0.3)
    place(s, riser(2.6), EV['pullback'] - 1.6, 0.5)
    place(s, soft_impact(), EV['pullback'] + 1.0, 0.55)
    place(s, shimmer(3.0), EV['pullback'] + 1.0, 0.6)
    for i in range(3):
        place(s, blip(1200 + 200 * i, 1800 + 200 * i, 0.09), EV[f'text{i + 1}'], 0.35)
    for t0 in (7.0, 17.0, 30.0):
        place(s, whoosh(1.6, 250, 1800), t0 - 0.8, 0.3)
    place(s, blip(1000, 1500, 0.08), EV['label_app'], 0.3)
    return s


def voice_chain(x):
    x = filt(x, 'high', 90, 2)
    x = x + 0.35 * filt(x, 'band', [2400, 5200], 2)
    sib = filt(x, 'band', [5500, 9500], 2)
    att = np.exp(-1 / (0.004 * SR)); env = signal.lfilter([1 - att], [1, -att], np.abs(sib)).astype(np.float32)
    thr = np.percentile(env, 95) + 1e-6
    red = np.clip(env - thr, 0, None) / thr
    x = x - sib * np.clip(2.5 * red, 0, 0.7)
    ea = np.exp(-1 / (0.004 * SR)); er = np.exp(-1 / (0.13 * SR))
    e = np.maximum(signal.lfilter([1 - ea], [1, -ea], np.abs(x)), signal.lfilter([1 - er], [1, -er], np.abs(x)))
    env_db = 20 * np.log10(e + 1e-6); thr_db = -20.0; ratio = 3.0
    gr = np.maximum(env_db - thr_db, 0) * (1 - 1 / ratio)
    g = (10 ** (-gr / 20)).astype(np.float32)
    g = signal.lfilter([1 - er], [1, -er], g).astype(np.float32)
    return rms_norm(x * g, 0.125).astype(np.float32)


def build_vo():
    voc = np.zeros(N, np.float32)
    for v in TL['vo']:
        with wave.open(os.path.join(AUD, f"vo_{v['i']}_trim.wav")) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        place(voc, voice_chain(x), v['start'])
    a = np.abs(voc)
    att = np.exp(-1 / (0.02 * SR)); rel = np.exp(-1 / (0.35 * SR))
    e_fast = signal.lfilter([1 - att], [1, -att], a).astype(np.float32)
    e_slow = signal.lfilter([1 - rel], [1, -rel], a).astype(np.float32)
    return voc, np.clip(np.maximum(e_fast, e_slow) / 0.06, 0, 1)


def write_wav(path, L, R):
    out = np.stack([L, R], 1)[:int(TOTAL * SR)]
    with wave.open(path, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(out, -1, 1) * 32767).astype(np.int16).tobytes())
    return out


def measure(path):
    r = subprocess.run([FF, '-hide_banner', '-nostats', '-i', path, '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True)
    s = r.stderr[r.stderr.rfind('Summary:'):]
    I = float(re.search(r'I:\s+(-?[\d.]+|-inf) LUFS', s).group(1))
    peak = float(re.search(r'Peak:\s+(-?[\d.]+|-inf) dBFS', s).group(1))
    return I, peak


def main():
    mL, mR = build_music()
    sfx = reverb(build_sfx(), 0.25)
    voc, denv = build_vo()
    voc = voc * (0.92 / (np.abs(voc).max() + 1e-9))
    duck = 1 - 0.6 * denv
    t = np.arange(N) / SR
    fade = np.clip(t / 1.5, 0, 1) * np.clip((TOTAL - t) / 1.2, 0, 1)
    L = (mL * duck * 0.9 + sfx * 0.7) * fade + voc
    R = (mR * duck * 0.9 + sfx * 0.7) * fade + voc
    peak = max(np.abs(L).max(), np.abs(R).max()); g = 0.9 / peak
    L = np.tanh(L * g * 1.05) / math.tanh(1.05); R = np.tanh(R * g * 1.05) / math.tanh(1.05)
    src = os.path.join(AUD, 'mix.wav'); dst = os.path.join(AUD, 'mix_master.wav')
    write_wav(src, L, R)
    I0, p0 = measure(src); print(f'mix: I={I0} LUFS  TP={p0} dBTP  (vo peak {np.abs(voc).max():.2f})')
    I_TARGET = -14.0; CEIL = 0.68
    def apply(s, d, gain_db):
        subprocess.run([FF, '-y', '-loglevel', 'error', '-i', s, '-af', f'volume={gain_db:.2f}dB,alimiter=limit={CEIL}:attack=3:release=60:level=false',
                        '-ar', '48000', '-ac', '2', '-c:a', 'pcm_s16le', d], check=True)
    apply(src, dst, I_TARGET - I0)
    I1, p1 = measure(dst)
    for _ in range(3):
        if abs(I_TARGET - I1) <= 0.15:
            break
        apply(dst, dst + '.tmp.wav', I_TARGET - I1); os.replace(dst + '.tmp.wav', dst); I1, p1 = measure(dst)
    print(f'master: I={I1} LUFS  TP={p1} dBTP -> {dst}')


if __name__ == '__main__':
    main()
