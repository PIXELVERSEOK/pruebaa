"""Parallel renderer: python3 render.py --stills 3.0 7.5 | --worker i --workers 2 | --f0 a --f1 b --out f | --concat | --mux"""
import sys, os, subprocess, argparse, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import imageio_ffmpeg
from PIL import Image
import engine, scenes

FF = imageio_ffmpeg.get_ffmpeg_exe()
BUILD = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(BUILD))
W, H, FPS = engine.W, engine.H, engine.FPS
OUT = os.path.join(BUILD, 'out')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--stills', nargs='*', type=float)
    ap.add_argument('--concat', action='store_true')
    ap.add_argument('--mux', action='store_true')
    ap.add_argument('--bench', type=int, default=0)
    ap.add_argument('--crf', default='20')
    ap.add_argument('--preset', default='slow')
    ap.add_argument('--f0', type=int, default=-1)
    ap.add_argument('--f1', type=int, default=-1)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    scenes.load_assets()
    total = scenes.TL['total']; nframes = int(round(total * FPS))

    if a.stills:
        os.makedirs(os.path.join(BUILD, 'stills'), exist_ok=True)
        for t in a.stills:
            t0 = time.time()
            img = scenes.render_frame(t, int(t * FPS))
            Image.fromarray((img * 255).astype(np.uint8)).save(os.path.join(BUILD, 'stills', f't{t:06.2f}.png'))
            print(f'still {t:6.2f}s  ({time.time() - t0:.2f}s)')
        return

    if a.bench:
        t0 = time.time()
        for f in range(a.bench):
            scenes.render_frame(20 + f / FPS, f)
        dt = time.time() - t0
        print(f'bench: {a.bench} frames in {dt:.1f}s -> {dt / a.bench * 1000:.0f} ms/frame')
        return

    if a.concat:
        parts = sorted(p for p in os.listdir(os.path.join(BUILD, 'parts')) if p.endswith('.mp4'))
        with open(os.path.join(BUILD, 'parts', 'list.txt'), 'w') as f:
            for p in parts:
                f.write(f"file '{os.path.join(BUILD, 'parts', p)}'\n")
        os.makedirs(OUT, exist_ok=True)
        subprocess.run([FF, '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', os.path.join(BUILD, 'parts', 'list.txt'),
                        '-c', 'copy', os.path.join(OUT, 'video_only.mp4')], check=True)
        print('concat ok:', len(parts), 'parts')
        return

    if a.mux:
        os.makedirs(OUT, exist_ok=True)
        final = os.path.join(ROOT, 'ASUS_PN64_componentes_por_dentro.mp4')
        mix = os.path.join(BUILD, 'audio', 'mix_master.wav' if os.path.exists(os.path.join(BUILD, 'audio', 'mix_master.wav')) else 'mix.wav')
        subprocess.run([FF, '-y', '-loglevel', 'error', '-i', os.path.join(OUT, 'video_only.mp4'), '-i', mix,
                        '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '256k', '-ar', '48000',
                        '-shortest', '-movflags', '+faststart', final], check=True)
        print('mux ok ->', final)
        return

    # ---- worker: render chunk [f0, f1)
    if a.f0 >= 0:
        f0, f1 = a.f0, min(nframes, a.f1)
    else:
        n = a.workers; per = (nframes + n - 1) // n
        f0, f1 = a.worker * per, min(nframes, (a.worker + 1) * per)
    os.makedirs(os.path.join(BUILD, 'parts'), exist_ok=True)
    out = a.out or os.path.join(BUILD, 'parts', f'part_{a.worker:02d}.mp4')
    cmd = [FF, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
           '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', a.crf, '-pix_fmt', 'yuv420p', '-g', '120', '-threads', '1',
           '-movflags', '+faststart', out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    for f in range(f0, f1):
        img = scenes.render_frame(f / FPS, f)
        p.stdin.write((img * 255).astype(np.uint8).tobytes())
        if (f - f0) % 150 == 0:
            print(f'[w{a.worker}] frame {f}/{f1}  {time.time() - t0:.0f}s elapsed', flush=True)
    p.stdin.close(); p.wait()
    print(f'[w{a.worker}] done {f1 - f0} frames in {time.time() - t0:.0f}s -> {out}', flush=True)


if __name__ == '__main__':
    main()
