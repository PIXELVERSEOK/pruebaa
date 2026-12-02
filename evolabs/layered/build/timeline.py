"""Timeline for the 45 s layered-architecture explainer: fixes the scene clock (0-7-17-30-40-45 s),
places the five voice-over sentences, derives word cues from the real pauses of the TTS audio,
and writes timeline.json + subs.srt."""
import os, json, wave, subprocess, re
import numpy as np
import imageio_ffmpeg

HERE = os.path.dirname(os.path.abspath(__file__))
AUD = os.path.join(HERE, 'audio')
SR = 48000
FF = imageio_ffmpeg.get_ffmpeg_exe()
TOTAL = 45.0
VO_START = [0.8, 5.6, 10.6, 15.3, 20.2]
VO_TEXT = ["Toda aplicación moderna se construye por capas.",
           "En la parte superior, la capa de aplicación interactúa con el usuario.",
           "Debajo, la lógica de negocio procesa las reglas.",
           "Y en la base, la capa de datos guarda la información.",
           "Servicios como autenticación, notificaciones y una API Gateway se conectan para que todo funcione de forma segura y escalable."]


def load(path):
    raw = subprocess.run([FF, '-v', 'error', '-i', path, '-f', 'f32le', '-ac', '1', '-ar', str(SR), '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def trim(x, thr_db=-42, pad=0.08):
    idx = np.where(np.abs(x) > 10 ** (thr_db / 20))[0]
    a = max(0, idx[0] - int(pad * SR)); b = min(len(x), idx[-1] + int(pad * SR))
    y = x[a:b].copy(); n = int(0.02 * SR)
    y[:n] *= np.linspace(0, 1, n, dtype=np.float32); y[-n:] *= np.linspace(1, 0, n, dtype=np.float32)
    return y


def pauses(x, thr_db=-36, min_gap=0.12):
    quiet = (np.abs(x) < 10 ** (thr_db / 20)).astype(np.int8)
    d = np.diff(np.concatenate([[0], quiet, [0]]))
    st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(a / SR, b / SR) for a, b in zip(st, en) if (b - a) / SR >= min_gap]


def fmt(t):
    h = int(t // 3600); m = int(t % 3600 // 60); s = t % 60
    return f'{h:02d}:{m:02d}:{s:06.3f}'.replace('.', ',')


def main():
    vo, clips = [], []
    for i, (t0, text) in enumerate(zip(VO_START, VO_TEXT), 1):
        x = trim(load(os.path.join(AUD, f'vo_{i}.wav'))); clips.append(x)
        with wave.open(os.path.join(AUD, f'vo_{i}_trim.wav'), 'wb') as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes((np.clip(x, -1, 1) * 0.89 * 32767).astype(np.int16).tobytes())
        vo.append({'i': i, 'start': t0, 'end': round(t0 + len(x) / SR, 3), 'dur': round(len(x) / SR, 3), 'text': text})
        print(f'vo_{i}: {t0:5.2f} -> {vo[-1]["end"]:5.2f}  ({vo[-1]["dur"]:.2f}s)')
    # word cues inside sentence 5 come from its real pauses:  "Servicios como autenticación, | notificaciones | y una a pe i | guéi uéi | se conectan | ... segura | y escalable."
    p5 = pauses(clips[4]); v5 = VO_START[4]
    def cue(k, back):
        return round(v5 + (p5[k][0] - back if k < len(p5) else 1.2 + 1.1 * k), 3)
    ev = {
        'cube_rise': 0.3, 'label_app': 3.0,
        'L1': round(VO_START[1] + 1.6, 3), 'L2': round(VO_START[2] + 0.35, 3), 'L3': round(VO_START[3] + 1.3, 3),
        'M1': cue(0, 0.9), 'M2': cue(1, 1.0), 'M3': cue(2, 0.8),
        'connect': round(v5 + (p5[3][1] if len(p5) > 3 else 5.2), 3),
        'surge': round(v5 + (p5[5][1] if len(p5) > 5 else 9.7), 3),
        'sql': 31.4, 'nosql': 32.6, 'cloud': 33.9, 'db_connect': 35.0,
        'pullback': 40.0, 'text1': 41.0, 'text2': 41.8, 'text3': 42.6,
    }
    tl = {'fps': 60, 'width': 1920, 'height': 1080, 'total': TOTAL, 'vo': vo, 'events': ev,
          'scenes': [[0, 7], [7, 17], [17, 30], [30, 40], [40, 45]]}
    json.dump(tl, open(os.path.join(HERE, 'timeline.json'), 'w'), indent=1, ensure_ascii=False)
    with open(os.path.join(HERE, '..', 'subs_es.srt'), 'w') as f:
        for k, v in enumerate(vo, 1):
            f.write(f"{k}\n{fmt(v['start'])} --> {fmt(v['end'] + 0.3)}\n{v['text']}\n\n")
    print('events:', ev)


if __name__ == '__main__':
    main()
