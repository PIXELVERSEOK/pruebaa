# pruebaa

## Vídeo: ASUS PN64 — conoce sus componentes por dentro (edición YouTube)

**Archivo a subir a YouTube:** `ASUS_PN64_componentes_por_dentro.mp4` (raíz del repo; máster CRF 17, ~21 Mb/s, 1920×1080 · 60 fps · 89,7 s · H.264 High + AAC 256 kbps, audio masterizado a −14 LUFS / −1,4 dBTP).
No se versiona (supera los 100 MB de GitHub). **Versión de distribución versionada** (≤100 MB, two‑pass 9,4 Mb/s + AAC 160 kbps):
`video/dist/ASUS_PN64_componentes_por_dentro.mp4` → https://raw.githubusercontent.com/PIXELVERSEOK/pruebaa/arena/8c4f7022-pruebaa/video/dist/ASUS_PN64_componentes_por_dentro.mp4

**Kit YouTube** (`video/youtube/`): `miniatura.jpg` (1280×720) y `descripcion_youtube.md` (3 títulos, descripción, capítulos generados desde `timeline.json`, tags).

Vídeo explicativo con motion graphics generados por código (no es un slideshow): cold open de 2,4 s ("¿Qué hay dentro?") con corte seco,
intro cinemática, despiece virtual, escenas de procesador, memoria RAM, gráfica integrada y SSD, y ensamblaje final con CTA de suscripción.
Narración en español (voz `voice-02`, procesada: HPF, presencia, de‑esser, compresor 3:1, pausas compactadas y tempo +20 %),
música electrónica a 120 BPM y SFX sintetizados y sincronizados con la imagen (impactos ±4 ms, whooshes ≤8 ms, narración ≤105 ms, grilla de beats 0,0 ms — `video/build/qa_audio.py`).

### Decisiones de diseño para YouTube
- **Retención:** cold open con la composición desplegada y la pregunta "¿Qué hay dentro?" antes de la intro; el título aparece a los 1,5 s de la intro; corte seco con flash (sin fundido) entre cold open e intro.
- **Zona segura del reproductor:** el HUD (índice de escena y barra de progreso) se colocó a 86/54 px del borde inferior para no quedar bajo los controles.
- **CTA:** en el cierre, cuando la narración dice "Suscríbete" (instante `cta_t` detectado automáticamente en las pausas de la narración), la tira de especificaciones se reemplaza por un botón animado "SUSCRÍBETE" con campanita y una línea para comentarios. El lockup queda centrado para dejar las esquinas libres a las end‑screens de YouTube Studio.
- **Loudness:** la mezcla se normaliza a −14 LUFS integrados (objetivo de YouTube) con techo de −1,5 dBTP en dos pasadas (`master_audio.py`).
- **Voz:** `voice-02` con cadena de procesamiento en `audio.py` (`voice_chain`); en `timeline.py` las pausas internas se compactan a 0,18 s y el tempo sube un 20 % (`atempo`, sin cambiar el tono) para el ritmo de la plataforma.

### Cómo se generó (`video/build/`)

| Archivo | Función |
|---|---|
| `timeline.py` | Recorta la narración (gate −42 dB), compacta pausas, aplica tempo y construye `timeline.json` (cold open + 7 escenas; los cortes dependen de la duración real de cada frase; detecta `cta_t`). |
| `cutout.py` | Chroma key de `assets/raw/*_green.png` (imágenes generadas del PN64, CPU, RAM, SSD y GPU sobre verde) → `assets/cut/*.png`; recorta las 5 fotos del repo a 16:9 → `assets/photo/`. |
| `engine.py` | Motor 2D: sprites premultiplicados, capas half‑res con glow, partículas, grid en perspectiva, tipografía cinética, bloom/viñeta/grano. |
| `scenes.py` | Cold open + 7 escenas (intro, despiece, CPU, RAM, GPU, SSD, cierre con CTA) y las transiciones (corte seco tras el cold open). |
| `render.py` | Render por chunks a FFmpeg (`--stills`, `--f0/--f1/--out`, `--concat`, `--mux` con `mix_master.wav`). |
| `audio.py` | Voz (`voice_chain`), música (kick/bajo/pad/arp/hats/clap, sidechain, reverb), SFX sincronizados al timeline y mezcla con ducking bajo la voz. |
| `master_audio.py` | Master de loudness a −14 LUFS / −1,5 dBTP (two‑pass `loudnorm`) → `audio/mix_master.wav`. |
| `thumbnail.py` | Miniatura 1280×720 compuesta con el mismo lenguaje visual → `video/youtube/miniatura.jpg`. |
| `youtube_meta.py` | Títulos, descripción con capítulos desde `timeline.json` y tags → `video/youtube/descripcion_youtube.md`. |
| `qa_audio.py` / `qa_video.py` | Verificación de sincronismo de la mezcla y del MP4 final (frames, A/V, pico, contact sheet con los límites de chunk). |
| `serve.py` | Servidor estático del preview con soporte Range y `Content-Disposition: attachment`. |

Flujo: narración (`generate_speech`, voz `voice-02`) → `python3 timeline.py` → `python3 cutout.py` → `python3 audio.py` → `python3 master_audio.py` →
`python3 render.py --stills …` (QA visual) → `render.py --f0 a --f1 b --out parts/part_XX.mp4 --crf 17` en 5 chunks → `--concat` → `--mux` → `qa_video.py`.
Versión de distribución: `ffmpeg -i máster.mp4 -c:v libx264 -preset medium -b:v 9.4M -pass 1/2 -c:a aac -b:a 160k`.

Specs usadas en los textos (fuente: ficha oficial ASUS ExpertCenter PN64): Intel Core 12.ª/13.ª gen (i3‑1220P / i5‑12500H / i7‑12700H, hasta 14 núcleos · 20 hilos · 4,7 GHz · cTDP 35 W),
DDR5‑4800 SO‑DIMM (2 ranuras, hasta 32 GB), Intel UHD / Iris Xe integrada, hasta 4 monitores 4K, M.2 NVMe PCIe 4.0 + SATA 2.5", 120 × 130 × 58 mm (0,9 L).

### Imágenes originales del repo

`Asus pn64.jpg`, `grafica integrada intel hud.jpg`, `intel core 12 generacion.jpg`, `memoria ram 16gb (2x8).jpg`, `ssd 480gb.jpg`.
