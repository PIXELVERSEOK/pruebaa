"""Build timeline.json (scene boundaries driven by narration durations) + trimmed narration wavs.
YouTube edition: a 2.4 s cold open ('hook') precedes the intro (hard smash-cut), and the final scene stores
cta_t = local time where the 'Suscríbete' sentence starts (detected from the narration pauses)."""
import os, json, wave, subprocess
import numpy as np
import imageio_ffmpeg

BUILD = os.path.dirname(os.path.abspath(__file__))
AUD = os.path.join(BUILD, 'audio')
SR = 48000
FF = imageio_ffmpeg.get_ffmpeg_exe()

NAMES = ['intro', 'despiece', 'cpu', 'ram', 'gpu', 'ssd', 'final']
HOOK_DUR = 2.4                                      # cold open before the intro (no narration)
OFFSETS = [0.9, 0.7, 0.7, 0.7, 0.7, 0.7, 1.0]       # narration starts this many s after picture start
TAILS = [0.9, 0.7, 0.7, 0.7, 0.7, 0.7, 3.6]         # time after narration end until scene end
OVERLAP = 0.5                                       # transition overlap
TEMPO = 1.20                                        # pitch-preserving tempo lift (YouTube pacing; voice-02 articulates slowly)
MAX_PAUSE = 0.18                                    # internal silences longer than this get compressed


def load_mono(path, tempo=1.0):
    cmd = [FF, '-v', 'error', '-i', path]
    if tempo != 1.0:
        cmd += ['-af', f'atempo={tempo}']
    cmd += ['-f', 'f32le', '-ac', '1', '-ar', str(SR), '-']
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def tighten_pauses(x, thr_db=-38, max_gap=MAX_PAUSE, min_gap=0.12):
    """Compress internal silences (>= min_gap) down to max_gap seconds. Cuts happen inside near-silence."""
    quiet = (np.abs(x) < 10 ** (thr_db / 20)).astype(np.int8)
    d = np.diff(np.concatenate([[0], quiet, [0]]))
    st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    keep = np.ones(len(x), bool); cut = int(max_gap * SR)
    for a, b in zip(st, en):
        if (b - a) / SR >= min_gap and b - a > cut:
            keep[a + cut:b] = False
    return x[keep]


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


def pauses(x, thr_db=-38, min_gap=0.16):
    """Internal silences [(t0, t1), ...] longer than min_gap seconds."""
    quiet = (np.abs(x) < 10 ** (thr_db / 20)).astype(np.int8)
    d = np.diff(np.concatenate([[0], quiet, [0]]))
    st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(a / SR, b / SR) for a, b in zip(st, en) if (b - a) / SR >= min_gap]


def save_wav16(path, x):
    x = x / (np.abs(x).max() + 1e-9) * 0.89
    with wave.open(path, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def main():
    global TEMPO
    tempo = TEMPO or 1.0
    for _ in range(2):
        clips = []
        for i in range(1, len(NAMES) + 1):
            raw = load_mono(os.path.join(AUD, f'narr_{i:02d}.wav'), tempo)
            clips.append(tighten_pauses(trim(raw)))
        total = sum(len(c) for c in clips) / SR
        if TEMPO is not None or _ == 1 or abs(total - NARR_TARGET) < 1.0:
            break
        tempo = max(1.0, min(1.2, tempo * total / NARR_TARGET))
        print(f'raw narration {total:.1f}s -> tempo {tempo:.3f}')
    TEMPO = tempo
    durs = []
    for i, (name, x) in enumerate(zip(NAMES, clips), 1):
        save_wav16(os.path.join(AUD, f'narr_{i:02d}_trim.wav'), x)
        durs.append(len(x) / SR)
        print(f'narr_{i:02d}: {len(x)/SR:5.2f}s')
    scenes = [{'name': 'hook', 'start': 0.0, 'end': HOOK_DUR, 'narr_start': None, 'narr_end': None, 'narr_dur': 0.0}]
    start = HOOK_DUR
    for i, name in enumerate(NAMES):
        ns = start + OFFSETS[i]
        ne = ns + durs[i]
        end = ne + TAILS[i]
        sc = {'name': name, 'narr': i + 1, 'start': round(start, 3), 'end': round(end, 3),
              'narr_start': round(ns, 3), 'narr_end': round(ne, 3), 'narr_dur': round(durs[i], 3)}
        if name == 'intro':
            sc['cut'] = True          # hard smash-cut from the cold open
        if name == 'final':
            x = load_mono(os.path.join(AUD, 'narr_07_trim.wav'))
            cand = [b for a, b in pauses(x) if b >= 0.5 * durs[i]]
            sc['cta_t'] = round(OFFSETS[i] + (cand[0] if cand else 0.62 * durs[i]), 3)
        scenes.append(sc)
        start = end - OVERLAP
    total = scenes[-1]['end']
    tl = {'fps': 60, 'width': 1920, 'height': 1080, 'total': round(total, 3), 'scenes': scenes}
    with open(os.path.join(BUILD, 'timeline.json'), 'w') as f:
        json.dump(tl, f, indent=1)
    print('narration durations:', [round(d, 2) for d in durs], 'sum', round(sum(durs), 2))
    for s in scenes:
        extra = f"  cta_t={s['cta_t']}" if 'cta_t' in s else ('  [cut]' if s.get('cut') else '')
        print(f"{s['name']:9s} start {s['start']:6.2f}  narr {s['narr_start'] and round(s['narr_start'],2)}-{s['narr_end'] and round(s['narr_end'],2)}  end {s['end']:6.2f}{extra}")
    print('TOTAL', round(total, 2), 's')


if __name__ == '__main__':
    main()
