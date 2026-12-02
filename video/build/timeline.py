"""Build timeline.json (scene boundaries driven by narration durations) + trimmed narration wavs."""
import os, json, wave, subprocess
import numpy as np
import imageio_ffmpeg

BUILD = os.path.dirname(os.path.abspath(__file__))
AUD = os.path.join(BUILD, 'audio')
SR = 48000
FF = imageio_ffmpeg.get_ffmpeg_exe()

NAMES = ['intro', 'despiece', 'cpu', 'ram', 'gpu', 'ssd', 'final']
OFFSETS = [1.9, 0.7, 0.7, 0.7, 0.7, 0.7, 1.1]   # narration starts this many s after picture start
TAILS = [1.1, 0.9, 0.9, 0.9, 0.9, 0.9, 4.6]      # time after narration end until scene end
OVERLAP = 0.5                                      # transition overlap


def load_mono(path):
    raw = subprocess.run([FF, '-v', 'error', '-i', path, '-f', 'f32le', '-ac', '1', '-ar', str(SR), '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def trim(x, thr_db=-42, pad=0.10):
    env = np.abs(x)
    thr = 10 ** (thr_db / 20)
    idx = np.where(env > thr)[0]
    if len(idx) == 0:
        return x
    a = max(0, idx[0] - int(pad * SR)); b = min(len(x), idx[-1] + int(pad * SR))
    y = x[a:b].copy()
    n = int(0.02 * SR)
    y[:n] *= np.linspace(0, 1, n, dtype=np.float32); y[-n:] *= np.linspace(1, 0, n, dtype=np.float32)
    return y


def save_wav16(path, x):
    x = x / (np.abs(x).max() + 1e-9) * 0.89
    with wave.open(path, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def main():
    durs = []
    for i, name in enumerate(NAMES, 1):
        src = os.path.join(AUD, f'narr_{i:02d}.wav')
        x = trim(load_mono(src))
        save_wav16(os.path.join(AUD, f'narr_{i:02d}_trim.wav'), x)
        durs.append(len(x) / SR)
    scenes = []
    start = 0.0
    for i, name in enumerate(NAMES):
        ns = start + OFFSETS[i]
        ne = ns + durs[i]
        end = ne + TAILS[i]
        scenes.append({'name': name, 'start': round(start, 3), 'end': round(end, 3),
                       'narr_start': round(ns, 3), 'narr_end': round(ne, 3), 'narr_dur': round(durs[i], 3)})
        start = end - OVERLAP
    total = scenes[-1]['end']
    tl = {'fps': 60, 'width': 1920, 'height': 1080, 'total': round(total, 3), 'scenes': scenes}
    with open(os.path.join(BUILD, 'timeline.json'), 'w') as f:
        json.dump(tl, f, indent=1)
    print('narration durations:', [round(d, 2) for d in durs], 'sum', round(sum(durs), 2))
    for s in scenes:
        print(f"{s['name']:9s} start {s['start']:6.2f}  narr {s['narr_start']:6.2f}-{s['narr_end']:6.2f}  end {s['end']:6.2f}")
    print('TOTAL', round(total, 2), 's')


if __name__ == '__main__':
    main()
