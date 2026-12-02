"""Chunked renderer: python3 render.py --stills t... | --f0 a --f1 b --out f | --concat | --mux | --qa file"""
import sys, os, subprocess, argparse, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import imageio_ffmpeg
from PIL import Image
import scene

FF = imageio_ffmpeg.get_ffmpeg_exe()
W, H, FPS = scene.W, scene.H, scene.FPS
OUT = os.path.join(HERE, 'out'); PARTS = os.path.join(HERE, 'parts')
TOTAL = scene.TOTAL; NFRAMES = int(round(TOTAL * FPS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stills', nargs='*', type=float)
    ap.add_argument('--f0', type=int, default=-1); ap.add_argument('--f1', type=int, default=-1)
    ap.add_argument('--out', default=''); ap.add_argument('--crf', default='17'); ap.add_argument('--preset', default='slow')
    ap.add_argument('--concat', action='store_true'); ap.add_argument('--mux', action='store_true')
    a = ap.parse_args()
    if a.stills:
        os.makedirs(os.path.join(HERE, 'stills'), exist_ok=True)
        for t in a.stills:
            t0 = time.time(); img = scene.render_frame(t, int(round(t * FPS)))
            Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(os.path.join(HERE, 'stills', f't{t:06.2f}.png'))
            print(f'still {t:6.2f}s ({time.time() - t0:.2f}s)', flush=True)
        return
    if a.concat:
        parts = sorted(p for p in os.listdir(PARTS) if p.endswith('.mp4'))
        with open(os.path.join(PARTS, 'list.txt'), 'w') as f:
            for p in parts:
                f.write(f"file '{os.path.join(PARTS, p)}'\n")
        subprocess.run([FF, '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', os.path.join(PARTS, 'list.txt'),
                        '-c', 'copy', os.path.join(OUT, 'video_only.mp4')], check=True)
        print('concat ok:', len(parts), 'parts'); return
    if a.mux:
        final = os.path.join(HERE, '..', 'Layered_Architecture_1080p60.mp4')
        mix = os.path.join(HERE, 'audio', 'mix_master.wav' if os.path.exists(os.path.join(HERE, 'audio', 'mix_master.wav')) else 'mix.wav')
        subprocess.run([FF, '-y', '-loglevel', 'error', '-i', os.path.join(OUT, 'video_only.mp4'), '-i', mix,
                        '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '256k', '-ar', '48000',
                        '-t', f'{TOTAL}', '-movflags', '+faststart', final], check=True)
        print('mux ok ->', os.path.abspath(final)); return
    f0, f1 = a.f0, min(NFRAMES, a.f1)
    os.makedirs(PARTS, exist_ok=True)
    out = a.out
    cmd = [FF, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
           '-an', '-c:v', 'libx264', '-preset', a.preset, '-crf', a.crf, '-pix_fmt', 'yuv420p', '-g', '120', '-threads', '1',
           '-x264-params', 'aq-mode=3', '-movflags', '+faststart', out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    for f in range(f0, f1):
        img = scene.render_frame(f / FPS, f)
        p.stdin.write((np.clip(img, 0, 1) * 255).astype(np.uint8).tobytes())
        if (f - f0) % 60 == 0:
            print(f'[{os.path.basename(out)}] frame {f}/{f1}  {time.time() - t0:.0f}s', flush=True)
    p.stdin.close(); p.wait()
    print(f'[{os.path.basename(out)}] done {f1 - f0} frames in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
