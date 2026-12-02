# Layered Architecture — explainer de 45 s (EVOLABS)

**Vídeo:** `Layered_Architecture_1080p60.mp4` (1920×1080 · 60 fps · 45,0 s · H.264 High, x264 `preset slow` CRF 17 · AAC 256 kbps,
maestro de audio a **−14,1 LUFS / −2,2 dBTP**). Subtítulos: `subs_es.srt` (locución en español; los rótulos en pantalla están en inglés, como pide el guion).

**Idea visual:** un único plano continuo en 3D isométrico (cámara ortográfica con órbita y retroceso suaves) sobre una retícula *blueprint* navy.
El cubo de nodos (aplicación) se eleva; debajo se apilan tres capas de vidrio —Application, Business Logic, Data—; los servicios
(API Gateway, Auth, Notifications) entran desde la izquierda en escalera flotante y se conectan a un bus vertical con líneas discontinuas neón
por las que viajan pulsos de datos; abajo se encienden SQL, NoSQL y Cloud Storage conectados a la capa de datos; la cámara se retira
mostrando el sistema completo y el cierre "Scalable. Secure. Modular.". Paneles glassmorphism para las etiquetas, luz volumétrica, bloom, grano fino.

## Estructura (reloj fijo del brief) y sincronización con la locución

| Escena | Tiempo | Qué ocurre | Locución |
|---|---|---|---|
| 1 | 0–7 s | Cubo de nodos se eleva (0,3 s), rótulo "Application" (3,0 s) | "Toda aplicación moderna se construye por capas." (0,8 s) |
| 2 | 7–17 s | Capas Application (7,2 s) · Business Logic (10,95 s) · Data (16,6 s); órbita lenta | frases 2–4, cada capa aparece con su frase |
| 3 | 17–30 s | Auth (21,5 s) · Notifications (22,8 s) · API Gateway (23,7 s) — instantes tomados de las pausas reales de la voz —; bus y conexiones (25,4 s) | frase 5 (20,2 s) |
| 4 | 30–40 s | SQL (31,4) · NoSQL (32,6) · Cloud Storage (33,9); conexiones a Data (35,0) | — |
| 5 | 40–45 s | Retroceso de cámara, red completa con pulsos; "Scalable." (41,0) "Secure." (41,8) "Modular." (42,6) | — |

La locución se generó por frases (5 clips, voz `voice-04`, asignada automáticamente al omitirse la votación) para conocer la duración exacta de cada una;
`timeline.py` mide los clips, detecta las pausas internas de la frase 5 y escribe `timeline.json` (eventos) y `subs_es.srt`.
"API Gateway" se escribió fonéticamente para la TTS ("a pe i guéi uéi") y se muestra con su grafía en pantalla.

## Audio

Banda ambiental electrónica sintetizada (pads desafinados Am9–Fmaj7–Cmaj7–G6 con apertura lenta del filtro, pulso sub por acorde, textura de aire,
arpegio suave desde la escena 2), *whooshes* suaves en cada aparición (cubo, capas, módulos, bases de datos, retroceso), *blips* de interfaz en cada
rótulo y un *swell* en "segura y escalable". Voz con HPF, presencia, de‑esser y compresor 3:1; *ducking* de la música bajo la voz; master a −14 LUFS con limitador *lookahead*.

## Producción (`build/`)

| Archivo | Función |
|---|---|
| `timeline.py` | Mide la locución, deriva los instantes de cada evento y escribe `timeline.json` + `subs_es.srt`. |
| `scene.py` | Escena completa: cámara por *keyframes*, piezas 3D (cubo, capas, módulos, BBDD), bus de conexiones con pulsos, etiquetas glass, HUD, texto final. |
| `../../build/e3d.py` | Rasterizador 3D por software: cámara ortográfica, mallas con color/alpha/emisivo por cara, z‑buffer, paso translúcido ordenado, supermuestreo 2×. |
| `../../build/engine.py` | Motor 2D: capas, glow, tipografía, partículas, bloom/viñeta/grano. |
| `audio.py` | Música, SFX, voz, mezcla y master de loudness. |
| `render.py` | Render por chunks → x264 (`preset slow`, CRF 17), `--concat`, `--mux`. |
| `qa.py` | Frames, duración, LUFS/true peak, desfase de la vía de audio y hoja de contacto del MP4 final. |

Flujo: `generate_speech` (5 clips) → `python3 timeline.py` → `python3 render.py --stills …` (QA visual) → `render.py --f0/--f1` en 4 chunks
(2 workers) → `--concat` → `python3 audio.py` → `render.py --mux` → `python3 qa.py`.

Fuente de las fuentes tipográficas: Google Fonts (OFL): Barlow Condensed, Rajdhani, Share Tech Mono.
