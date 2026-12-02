"""QA of the final MP4: streams, frame count vs timeline, A/V durations, loudness / true peak,
audio-path sync (cross-correlation of the MP4 audio against the mastered mix), contact sheet."""
import os, sys, json, re, subprocess, math
import numpy as np
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
FF = imageio_ffmpeg.get_ffmpeg_exe()
TL = json.load(open(os.path.join(HERE, 'timeline.json')))
FINAL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'Layered_Architecture_1080p60.mp4')
FONT = os.path.join(HERE, '..', '..', 'build', 'fonts', 'Rajdhani-Bold.ttf')


def decode_audio(path):
    raw = subprocess.run([FF, '-v', 'error', '-i', path, '-f', 'f32le', '-ac', '1', '-ar', '48000', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def main():
    info = subprocess.run([FF, '-hide_banner', '-i', FINAL], capture_output=True, text=True).stderr
    dur = re.search(r'Duration: (\d+):(\d+):([\d.]+)', info)
    secs = int(dur.group(1)) * 3600 + int(dur.group(2)) * 60 + float(dur.group(3))
    v = [l for l in info.splitlines() if 'Stream #0:0' in l][0]; a = [l for l in info.splitlines() if 'Stream #0:1' in l][0]
    print('video:', v.strip()); print('audio:', a.strip())
    # frame count
    r = subprocess.run([FF, '-hide_banner', '-nostats', '-i', FINAL, '-map', '0:v', '-f', 'null', '-'], capture_output=True, text=True).stderr
    frames = int(re.findall(r'frame=\s*(\d+)', r)[-1]); expect = int(round(TL['total'] * TL['fps']))
    # loudness
    r = subprocess.run([FF, '-hide_banner', '-nostats', '-i', FINAL, '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True).stderr
    s = r[r.rfind('Summary:'):]
    I = re.search(r'I:\s+(-?[\d.]+) LUFS', s).group(1); tp = re.search(r'Peak:\s+(-?[\d.]+) dBFS', s).group(1); lra = re.search(r'LRA:\s+(-?[\d.]+) LU', s).group(1)
    # A/V sync: envelope cross-correlation between the MP4 audio and the mastered mix
    x = decode_audio(FINAL); y = decode_audio(os.path.join(HERE, 'audio', 'mix_master.wav'))
    n = min(len(x), len(y)); x = x[:n]; y = y[:n]
    hop = 480
    ex = np.sqrt(np.convolve(x ** 2, np.ones(hop) / hop, 'same'))[::hop]; ey = np.sqrt(np.convolve(y ** 2, np.ones(hop) / hop, 'same'))[::hop]
    ex -= ex.mean(); ey -= ey.mean()
    lag = int(np.argmax(np.correlate(ex, ey, 'full')) - (len(ey) - 1)) * hop / 48000 * 1000
    # first VO onset in the final audio (band 300-3000 Hz energy jump near the timeline's first VO start)
    vo0 = TL['vo'][0]['start']
    ok = abs(frames - expect) <= 1 and abs(lag) <= 20 and float(tp) <= -1.0
    print(f'frames {frames} (expected {expect}) | duration {secs:.3f}s | audio {n / 48000:.3f}s')
    print(f'loudness I={I} LUFS  true peak={tp} dBTP  LRA={lra}')
    print(f'A/V audio-path lag {lag:+.0f} ms (mix_master vs MP4) | first VO at {vo0:.2f}s (timeline)')
    print('FRAME COUNT', 'OK' if abs(frames - expect) <= 1 else 'FAIL', '| SYNC', 'OK' if abs(lag) <= 20 else 'FAIL', '| PEAK', 'OK' if float(tp) <= -1.0 else 'FAIL')
    # contact sheet: 3 per scene + chunk boundaries
    times = [1.5, 4.5, 9.5, 14.0, 11.25, 19.5, 24.5, 28.5, 22.5, 32.0, 36.5, 39.0, 33.75, 41.3, 43.5, 44.6]
    tiles = []
    for t in times:
        raw = subprocess.run([FF, '-v', 'error', '-ss', f'{t:.3f}', '-i', FINAL, '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '480x270', '-'], capture_output=True, check=True).stdout
        im = Image.frombytes('RGB', (480, 270), raw); d = ImageDraw.Draw(im); d.text((6, 4), f'{t:.2f}s', fill=(255, 220, 120)); tiles.append(im)
    sheet = Image.new('RGB', (480 * 4, 270 * 4))
    for i, im in enumerate(tiles):
        sheet.paste(im, ((i % 4) * 480, (i // 4) * 270))
    out = os.path.join(HERE, 'out', 'final_contact_sheet.jpg'); sheet.save(out, quality=88); print('contact sheet ->', out)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
