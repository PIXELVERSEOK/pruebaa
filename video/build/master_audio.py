"""Loudness master for YouTube: linear gain to -14 LUFS (EBU R128) + lookahead limiter with a -3.3 dBFS ceiling,
leaving headroom for AAC inter-sample overshoot (final MP4 lands <= -1 dBTP). Writes audio/mix_master.wav."""
import os, re, subprocess
import imageio_ffmpeg

BUILD = os.path.dirname(os.path.abspath(__file__))
AUD = os.path.join(BUILD, 'audio')
FF = imageio_ffmpeg.get_ffmpeg_exe()
SRC = os.path.join(AUD, 'mix.wav')
DST = os.path.join(AUD, 'mix_master.wav')
I_TARGET = -14.0
CEIL = 0.68          # limiter ceiling (linear) ~ -3.3 dBFS
LIMIT = f'alimiter=limit={CEIL}:attack=3:release=60:level=false'


def measure(path):
    r = subprocess.run([FF, '-hide_banner', '-nostats', '-i', path, '-af', 'ebur128=peak=true', '-f', 'null', '-'],
                       capture_output=True, text=True)
    s = r.stderr[r.stderr.rfind('Summary:'):]
    I = float(re.search(r'I:\s+(-?[\d.]+|-inf) LUFS', s).group(1))
    peak = float(re.search(r'Peak:\s+(-?[\d.]+|-inf) dBFS', s).group(1))
    return I, peak


def apply(src, dst, gain_db):
    subprocess.run([FF, '-y', '-loglevel', 'error', '-i', src, '-af', f'volume={gain_db:.2f}dB,{LIMIT}',
                    '-ar', '48000', '-ac', '2', '-c:a', 'pcm_s16le', dst], check=True)


def main():
    I0, p0 = measure(SRC)
    print(f'source: I={I0} LUFS  true peak={p0} dBTP')
    apply(SRC, DST, I_TARGET - I0)
    I1, p1 = measure(DST)
    if abs(I_TARGET - I1) > 0.1:                       # compensate the small loudness loss caused by limiting
        tmp = DST + '.tmp.wav'
        apply(DST, tmp, I_TARGET - I1)
        os.replace(tmp, DST)
        I1, p1 = measure(DST)
    print(f'master: I={I1} LUFS  true peak={p1} dBTP  -> {DST}')


if __name__ == '__main__':
    main()
