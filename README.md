# pruebaa

## Vídeo: ASUS PN64 — conoce sus componentes por dentro (edición YouTube)

**Archivo a subir a YouTube:** `ASUS_PN64_componentes_por_dentro.mp4` (raíz del repo; máster x264 `preset slow` · CRF 16 · `aq-mode=3`, ~37 Mb/s,
1920×1080 · 60 fps · 64,0 s · H.264 High + AAC 256 kbps, audio masterizado a **−14,1 LUFS / −1,2 dBTP**). No se versiona (supera los 100 MB de GitHub).
**Versión de distribución versionada** (≤100 MB, two‑pass 10 Mb/s + AAC 256 kbps): `video/dist/ASUS_PN64_componentes_por_dentro.mp4`
→ https://raw.githubusercontent.com/PIXELVERSEOK/pruebaa/arena/8c4f7022-pruebaa/video/dist/ASUS_PN64_componentes_por_dentro.mp4

**Kit YouTube** (`video/youtube/`): `miniatura.jpg` (1280×720) y `descripcion_youtube.md` (3 títulos, descripción, capítulos generados desde `timeline.json`, tags).

Vídeo explicativo con motion graphics generados por código (no es un slideshow): cold open de 2,4 s ("¿Qué hay dentro?") con corte seco,
intro cinemática, despiece virtual, escenas de procesador, memoria RAM, gráfica integrada y SSD, y ensamblaje final con CTA de suscripción.
Narración en español (voz `voice-03`), música electrónica a 120 BPM y SFX sintetizados y sincronizados con la imagen
(impactos ≤9 ms, whooshes ≤8 ms, narración ≤107 ms, grilla de beats 0,0 ms — `video/build/qa_audio.py`).

### Decisiones de diseño para YouTube
- **Pronunciación exacta:** el texto que se envía a la TTS está escrito en castellano fonético para que no lea siglas ni números en inglés
  ("pe ene sesenta y cuatro", "de de erre cinco", "ese ese de", "u hache de", "cuatro ka", "cuatro coma siete gigahercios", "eme dos ene uve eme e");
  la tipografía en pantalla conserva la grafía correcta (PN64, DDR5, SSD, UHD, 4K, 4,7 GHz, M.2 NVMe).
- **Voz:** cadena de procesamiento en `audio.py` (`voice_chain`: HPF 90 Hz, presencia 2,4–5,2 kHz, de‑esser, compresor 3:1, nivel −18 dBFS RMS);
  en `timeline.py` las pausas internas se compactan a 0,2 s y el tempo se ajusta de forma adaptativa (1,0–1,2×, `atempo` sin cambiar el tono) para que la narración sume ≈66 s.
- **Retención:** cold open con la composición desplegada y la pregunta "¿Qué hay dentro?" antes de la intro; título a los 1,5 s de la intro; corte seco con flash entre cold open e intro.
- **Zona segura del reproductor:** el HUD (índice de escena y barra de progreso) a 86/54 px del borde inferior.
- **CTA:** en el cierre, cuando la narración dice "Suscríbete" (instante `cta_t` detectado en las pausas de la narración), la tira de especificaciones se reemplaza por un botón animado "SUSCRÍBETE" con campanita y una línea para comentarios; el lockup queda centrado para dejar las esquinas libres a las end‑screens.
- **Loudness:** gain lineal a −14 LUFS + limitador *lookahead* a −3,3 dBFS (`master_audio.py`), dejando margen para el sobrepico del AAC (el MP4 final queda ≤ −1 dBTP).
- **Encodeo:** máster con x264 `preset slow`, CRF 16 y `aq-mode=3` (optimizado para contenido oscuro); versión de distribución two‑pass a 10 Mb/s.

### Cómo se generó (`video/build/`)

| Archivo | Función |
|---|---|
| `timeline.py` | Recorta la narración (gate −42 dB), compacta pausas, tempo adaptativo y construye `timeline.json` (cold open + 7 escenas; cortes según la duración real de cada frase; detecta `cta_t`). |
| `cutout.py` | Chroma key de `assets/raw/*_green.png` (imágenes generadas del PN64, CPU, RAM, SSD y GPU sobre verde) → `assets/cut/*.png`; recorta las 5 fotos del repo a 16:9 → `assets/photo/`. |
| `engine.py` | Motor 2D: sprites premultiplicados, capas half‑res con glow, partículas, grid en perspectiva, tipografía cinética, bloom/viñeta/grano. |
| `scenes.py` | Cold open + 7 escenas (intro, despiece, CPU, RAM, GPU, SSD, cierre con CTA) y las transiciones (corte seco tras el cold open). |
| `render.py` | Render por chunks a FFmpeg (`--stills`, `--f0/--f1/--out`, `--preset slow`, `--crf`, `--concat`, `--mux` con `mix_master.wav`). |
| `audio.py` | Voz (`voice_chain`), música (kick/bajo/pad/arp/hats/clap, sidechain, reverb), SFX sincronizados al timeline y mezcla con ducking bajo la voz. |
| `master_audio.py` | Master de loudness: −14 LUFS (EBU R128) + limitador lookahead → `audio/mix_master.wav`. |
| `thumbnail.py` | Miniatura 1280×720 compuesta con el mismo lenguaje visual → `video/youtube/miniatura.jpg`. |
| `youtube_meta.py` | Títulos, descripción con capítulos desde `timeline.json` y tags → `video/youtube/descripcion_youtube.md`. |
| `qa_audio.py` / `qa_video.py` | Verificación de sincronismo de la mezcla y del MP4 final (frames, A/V, pico, contact sheet con los límites de chunk). |
| `serve.py` | Servidor estático del preview con soporte Range y `Content-Disposition: attachment`. |

Flujo: narración (`generate_speech`, voz `voice-03`, texto fonético) → `python3 timeline.py` → `python3 cutout.py` → `python3 audio.py` → `python3 master_audio.py` →
`python3 render.py --stills …` (QA visual) → `render.py --f0 a --f1 b --out parts/part_XX.mp4 --crf 16` en 4 chunks → `--concat` → `--mux` → `qa_video.py`.
Versión de distribución: `ffmpeg -i máster.mp4 -c:v libx264 -b:v 10M -pass 1/2 -c:a copy`.

Specs usadas en los textos (fuente: ficha oficial ASUS ExpertCenter PN64): Intel Core 12.ª/13.ª gen (i3‑1220P / i5‑12500H / i7‑12700H, hasta 14 núcleos · 20 hilos · 4,7 GHz · cTDP 35 W),
DDR5‑4800 SO‑DIMM (2 ranuras, hasta 32 GB), Intel UHD / Iris Xe integrada, hasta 4 monitores 4K, M.2 NVMe PCIe 4.0 + SATA 2.5", 120 × 130 × 58 mm (0,9 L).

### Imágenes originales del repo

`Asus pn64.jpg`, `grafica integrada intel hud.jpg`, `intel core 12 generacion.jpg`, `memoria ram 16gb (2x8).jpg`, `ssd 480gb.jpg`.
