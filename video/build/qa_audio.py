"""Audio sync QA: compares audio/mix.wav against timeline.json expectations."""
import os, json, wave, math
import numpy as np
from scipy import signal

BUILD = os.path.dirname(os.path.abspath(__file__))
TL = json.load(open(os.path.join(BUILD, 'timeline.json')))
SR = 48000
with wave.open(os.path.join(BUILD, 'audio', 'mix.wav')) as w:
    n = w.getnframes()
    mix = np.frombuffer(w.readframes(n), np.int16).astype(np.float32).reshape(-1, 2) / 32768
mono = mix.mean(1)
dur = len(mix) / SR
print(f'mix: {dur:.3f} s  (timeline total {TL["total"]:.3f} s)  stereo peak L {np.abs(mix[:,0]).max():.3f} R {np.abs(mix[:,1]).max():.3f}')
assert abs(dur - TL['total']) < 0.05, 'duration mismatch'
ok = True


def envelope(x, win=0.010):
    k = int(win * SR); m = len(x) // k
    return np.sqrt((x[:m * k].reshape(m, k) ** 2).mean(1)), win


def find_peak_near(x, t_expect, win=0.6, band=None):
    if band:
        sos = signal.butter(2, band, 'band', fs=SR, output='sos'); x = signal.sosfilt(sos, x)
    env, win = envelope(x, 0.005)
    i0 = max(0, int((t_expect - win) / 0.005)); i1 = min(len(env), int((t_expect + win) / 0.005))
    j = i0 + int(np.argmax(env[i0:i1]))
    return j * 0.005


# 1) low-frequency impacts (explosion + final hit)
sc = {s['name']: s for s in TL['scenes']}
for name, t_exp in (('explosion', sc['despiece']['start'] + 0.55), ('final hit', sc['final']['start'] + 2.1)):
    t = find_peak_near(mono, t_exp, 0.4, band=[25, 160])
    d = t - t_exp
    flag = 'OK ' if abs(d) < 0.03 else 'BAD'
    ok &= abs(d) < 0.03
    print(f'{flag} {name:10s} expected {t_exp:7.3f}  detected {t:7.3f}  delta {d*1000:+5.0f} ms')

# 2) whoosh peaks around each cut midpoint (band 400-3000 Hz)
for s in TL['scenes'][1:]:
    mid = s['start'] - 0.5 * 0.5 + 0.9 * 0.58 - 0.9 * 0.5  # whoosh placed at start-0.9*0.58, peak at 0.58*dur -> ~ start - 0.0? compute directly
    t_exp = s['start'] - 0.9 * 0.58 + 0.9 * 0.58  # peak of whoosh = placement + 0.58*dur
    t = find_peak_near(mono, t_exp, 0.35, band=[500, 3000])
    d = t - t_exp
    flag = 'OK ' if abs(d) < 0.12 else 'BAD'
    ok &= abs(d) < 0.12
    print(f'{flag} whoosh->{s["name"]:9s} expected {t_exp:7.3f}  detected {t:7.3f}  delta {d*1000:+5.0f} ms')

# 3) narration presence: correlate mix envelope with each narration clip inside its slot
emix, win = envelope(mono, 0.02)
for s in TL['scenes']:
    if 'narr' not in s:
        continue
    i = s['narr']
    with wave.open(os.path.join(BUILD, 'audio', f'narr_{i:02d}_trim.wav')) as w:
        v = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    if v.ndim > 1 and v.shape[1] > 1:
        v = v.mean(1)
    ev, _ = envelope(v, win)
    i0 = int(s['narr_start'] / win); seg = emix[i0:i0 + len(ev)]
    L = min(len(seg), len(ev)); seg, ev2 = seg[:L], ev[:L]
    # high-pass the mix segment to emphasize the voice over the bass
    sos = signal.butter(2, 1.0, 'high', fs=1 / win, output='sos')
    a = np.clip(seg - signal.sosfilt(sos, seg), 0, None); b = np.clip(ev2 - signal.sosfilt(sos, ev2), 0, None)
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
    # onset of voice in the clip itself
    on = int(np.argmax(np.abs(v) > 0.02)) / SR
    flag = 'OK ' if r > 0.5 else 'BAD'
    ok &= r > 0.5
    print(f'{flag} narr {i} {s["name"]:9s} slot {s["narr_start"]:6.2f}-{s["narr_end"]:6.2f}  clip {len(v)/SR:5.2f}s  corr(mix,voice)={r:4.2f}  clip onset {on*1000:.0f} ms')

# 4) beat grid: the kick click + closed hat are the only 7-12 kHz transients ON the beat (16th hats are 125 ms away);
#    report the per-scene MEDIAN phase (other HF content like SSD crackle only widens the spread, it does not bias the median)
sos = signal.butter(4, [7000, 12000], 'band', fs=SR, output='sos')   # kick click + closed hat only (SFX of SSD/GPU live below 6.5 kHz)
import sys as _sys; _sys.path.insert(0, BUILD); import audio as _audio
voc_track, _ = _audio.build_narration()
resid = mono - voc_track[:len(mono)]            # music + SFX only (voice removed) so the voice's presence boost cannot bias the test
hf = signal.sosfilt(sos, resid)
env, _ = envelope(hf, 0.005)
h0 = sc['despiece']['start'] + 0.55; h1 = sc['final']['start']
rows = []
t = math.ceil(h0 / 0.5) * 0.5
while t < h1 - 0.2:
    i0 = int((t - 0.06) / 0.005); i1 = int((t + 0.06) / 0.005)
    rows.append((t, ((i0 + int(np.argmax(env[i0:i1]))) * 0.005 - t) * 1000)); t += 0.5
grid_ok = True
for s in TL['scenes']:
    ph = np.array([d for tt, d in rows if s['start'] <= tt < s['end']])
    if len(ph) < 3:
        continue
    med = float(np.median(ph)); good = abs(med) < 10
    grid_ok &= good
    print(f'{"OK " if good else "BAD"} beat grid {s["name"]:9s} n={len(ph):2d} median phase {med:+5.1f} ms (visual beat() peaks at t mod 0.5 = 0)')
ok &= grid_ok
print('AUDIO SYNC:', 'PASS' if ok else 'FAIL')
