"""QA of the encoded MP4: stream info, frame count, A/V duration, audio peak, contact sheet (incl. chunk boundaries)."""
import os, sys, re, subprocess, wave, math
import numpy as np
import imageio_ffmpeg
from PIL import Image

BUILD = os.path.dirname(os.path.abspath(__file__))
FF = imageio_ffmpeg.get_ffmpeg_exe()
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(BUILD)), 'ASUS_PN64_componentes_por_dentro.mp4')
TL = __import__('json').load(open(os.path.join(BUILD, 'timeline.json')))
out = os.path.join(BUILD, 'out'); os.makedirs(out, exist_ok=True)

info = subprocess.run([FF, '-hide_banner', '-i', path], capture_output=True, text=True).stderr
for ln in info.splitlines():
    if 'Duration' in ln or 'Stream #' in ln:
        print(ln.strip())
vdur = float(re.search(r'Duration: (\d+):(\d+):([\d.]+)', info).group(3)) + 60 * float(re.search(r'Duration: (\d+):(\d+)', info).group(2))

# exact frame count + decoded audio
st = subprocess.run([FF, '-hide_banner', '-nostats', '-i', path, '-map', '0:v', '-f', 'null', '-'], capture_output=True, text=True).stderr
frames = int(re.findall(r'frame=\s*(\d+)', st)[-1])
subprocess.run([FF, '-y', '-loglevel', 'error', '-i', path, '-vn', '-ac', '2', '-ar', '48000', os.path.join(out, 'qa_audio.wav')], check=True)
with wave.open(os.path.join(out, 'qa_audio.wav')) as w:
    a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32).reshape(-1, 2) / 32768
adur = len(a) / 48000
print(f'frames={frames}  video={vdur:.3f}s  audio={adur:.3f}s  timeline={TL["total"]:.3f}s  '
      f'audio peak L {np.abs(a[:,0]).max():.3f} R {np.abs(a[:,1]).max():.3f}  clipped samples {(np.abs(a) >= 0.999).sum()}')
exp = round(TL['total'] * 60)
print('FRAME COUNT', 'OK' if abs(frames - exp) <= 1 else f'MISMATCH (expected {exp})', '| A/V', 'OK' if abs(vdur - adur) < 0.2 else 'MISMATCH',
      '| PEAK', 'OK' if np.abs(a).max() < 0.999 else 'CLIPPING')

# contact sheet straight from the encoded file (checks the real encode + chunk joins)
bounds = [960, 1920, 2880]   # chunk boundaries of the current render (4 x ~960 frames)
times = [0.6, 4.0, 9.0, 12.3, 15.5, 17.6] + [b / 60 - 0.02 for b in bounds] + [b / 60 + 0.02 for b in bounds]
times += [24.0, 31.0, 36.0, 41.0, 47.0, 53.0, 57.5, 60.9, 62.8, 66.0, 70.6]
times = sorted(set(times))
tiles = []
for t in times:
    fp = os.path.join(out, f'qa_{t:06.2f}.png')
    subprocess.run([FF, '-y', '-loglevel', 'error', '-ss', f'{t:.4f}', '-i', path, '-frames:v', '1', fp], check=True)
    tiles.append((t, Image.open(fp).convert('RGB')))
cols = 6; tw, th = 480, 270
rows = math.ceil(len(tiles) / cols)
sheet = Image.new('RGB', (cols * tw, rows * th), (0, 0, 0))
for i, (t, im) in enumerate(tiles):
    im = im.resize((tw, th), Image.LANCZOS); sheet.paste(im, ((i % cols) * tw, (i // cols) * th))
sheet.save(os.path.join(out, 'final_contact_sheet.jpg'), quality=90)
print('contact sheet:', os.path.join(out, 'final_contact_sheet.jpg'), 'tiles:', ' '.join(f'{t:.2f}' for t in times))
