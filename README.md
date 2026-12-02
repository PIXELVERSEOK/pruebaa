# pruebaa

## Vídeo: ASUS PN64 — conoce sus componentes por dentro

**Descarga (enlace público, versionado en este repo):** `video/dist/ASUS_PN64_componentes_por_dentro.mp4`
— https://github.com/PIXELVERSEOK/pruebaa/raw/arena/8c4f7022-pruebaa/video/dist/ASUS_PN64_componentes_por_dentro.mp4
(1080p60 · H.264 two‑pass ~9,4 Mb/s + AAC 160 kbps · ~86 MB · 71,6 s).

**Máster** (`ASUS_PN64_componentes_por_dentro.mp4` en la raíz, CRF 17, ~190 MB): se genera con el pipeline de abajo; no se versiona porque supera el límite de 100 MB de GitHub.

Vídeo explicativo con motion graphics generados por código (no es un slideshow): intro cinemática, despiece virtual,
escenas de procesador, memoria RAM, gráfica integrada y SSD, y ensamblaje final con composición publicitaria.
Narración en español, música electrónica a 120 BPM y efectos de sonido sintetizados y sincronizados con la imagen
(impactos ±1 ms, whooshes ≤8 ms, narración ≤23 ms, grilla de beats 0 ms — ver `video/build/qa_audio.py`).

### Cómo se generó (`video/build/`)

| Archivo | Función |
|---|---|
| `timeline.py` | Recorta la narración y construye `timeline.json` (los cortes de escena dependen de la duración real de cada frase). |
| `cutout.py` | Chroma key de `assets/raw/*_green.png` (imágenes generadas del PN64, CPU, RAM, SSD y GPU sobre verde) → `assets/cut/*.png`; recorta las 5 fotos del repo a 16:9 → `assets/photo/`. |
| `engine.py` | Motor 2D: sprites premultiplicados, capas half‑res con glow, partículas, grid en perspectiva, tipografía cinética, bloom/viñeta/grano. |
| `scenes.py` | Las 7 escenas (intro, despiece, CPU, RAM, GPU, SSD, cierre) y las transiciones. |
| `render.py` | Render por chunks a FFmpeg (`--stills`, `--f0/--f1/--out`, `--concat`, `--mux`). |
| `audio.py` | Música (kick/bajo/pad/arp/hats/clap, sidechain, reverb), SFX sincronizados al timeline y mezcla con ducking bajo la voz. |
| `qa_audio.py` | Verifica la sincronización de la mezcla contra `timeline.json`. |
| `serve.py` | Servidor estático del preview con soporte Range y `Content-Disposition: attachment` (descarga directa). |

Flujo: narración (`generate_speech`, voz `voice-01`) → `python3 timeline.py` → `python3 cutout.py` → `python3 audio.py` →
`python3 render.py --stills …` (QA visual) → `render.py --f0 a --f1 b --out parts/part_XX.mp4 --crf 17` en 4 chunks → `--concat` → `--mux`.
Versión de distribución: `ffmpeg -i máster.mp4 -c:v libx264 -preset medium -b:v 9.4M -pass 1/2 -c:a aac -b:a 160k`.

Specs usadas en los textos (fuente: ficha oficial ASUS ExpertCenter PN64): Intel Core 12.ª/13.ª gen (i3‑1220P / i5‑12500H / i7‑12700H, hasta 14 núcleos · 20 hilos · 4,7 GHz · cTDP 35 W),
DDR5‑4800 SO‑DIMM (2 ranuras), Intel UHD / Iris Xe integrada, hasta 4 monitores 4K, M.2 NVMe PCIe 4.0 + SATA 2.5", 120 × 130 × 58 mm (0,9 L).

### Imágenes originales del repo

`Asus pn64.jpg`, `grafica integrada intel hud.jpg`, `intel core 12 generacion.jpg`, `memoria ram 16gb (2x8).jpg`, `ssd 480gb.jpg`.
