"""YouTube metadata (title options, description with chapters from timeline.json, tags) -> youtube/descripcion_youtube.md"""
import os, json

BUILD = os.path.dirname(os.path.abspath(__file__))
TL = json.load(open(os.path.join(BUILD, 'timeline.json')))
OUT = os.path.join(BUILD, '..', 'youtube'); os.makedirs(OUT, exist_ok=True)
CHAPTERS = {'hook': '¿Qué hay dentro? (cold open)', 'intro': 'El mini PC de menos de un litro', 'despiece': 'Despiece virtual',
            'cpu': 'Procesador Intel Core 12.ª gen', 'ram': 'Memoria DDR5', 'gpu': 'Gráfica integrada',
            'ssd': 'SSD y almacenamiento', 'final': 'Ensamblaje final y cierre'}


def ts(t):
    return f'{int(t // 60):02d}:{int(t % 60):02d}'


chapters = '\n'.join(f'{ts(s["start"])} {CHAPTERS.get(s["name"], s["name"])}' for s in TL['scenes'])
total = ts(TL['total'])
doc = f"""# ASUS PN64 por dentro — metadatos para YouTube

Duración del video: {total} · 1920×1080 · 60 fps · archivo a subir: `ASUS_PN64_componentes_por_dentro.mp4` (máster x264 preset slow · CRF 16, audio −14 LUFS / ≤ −1 dBTP).

## Título (opciones, ≤ 70 caracteres visibles)
1. ASUS PN64 por dentro: así es un mini PC de menos de un litro
2. Abrimos el ASUS PN64: qué hay DENTRO del mini PC
3. ASUS PN64 teardown: CPU, RAM, SSD y gráfica, por dentro

## Miniatura
`youtube/miniatura.jpg` (1280×720): "ASUS PN64 / POR DENTRO" + sello "TEARDOWN".

## Descripción
¿Qué esconde un mini PC de menos de un litro? Abrimos el ASUS ExpertCenter PN64 y te mostramos, pieza por pieza, sus componentes: procesador Intel Core de 12.ª generación, memoria DDR5, SSD y gráfica integrada. Motion graphics, despiece virtual y ensamblaje final.

⏱ Capítulos
{chapters}

🔧 Especificaciones (ficha oficial ASUS ExpertCenter PN64)
• Intel Core 12.ª / 13.ª gen (i3-1220P, i5-12500H, i7-12700H…) · hasta 14 núcleos / 20 hilos · 4,7 GHz Turbo · cTDP 35 W
• 2 × SO-DIMM DDR5-4800 (hasta 32 GB) · doble canal
• Gráfica Intel UHD (i3) o Iris Xe (i5/i7) · hasta 4 monitores 4K · 2 × HDMI 2.1 + USB-C DisplayPort 1.4
• 1 × M.2 2280 PCIe 4.0 x4 NVMe + 1 × SATA 2,5" · 2,5G LAN · WiFi 6E · entrada USB-C PD
• 120 × 130 × 58 mm (0,9 L) · 0,75 kg

Las imágenes de componentes son ilustraciones generadas para el video; las fotos de referencia provienen del producto real.

👉 Suscríbete y cuéntame en los comentarios qué otro dispositivo quieres que abramos por dentro.

#ASUS #PN64 #MiniPC #Teardown

## Tags
ASUS PN64, ASUS ExpertCenter PN64, mini PC, mini PC ASUS, teardown, despiece, por dentro, Intel Core 12ª generación, i7-12700H, DDR5, SSD, Intel UHD, Iris Xe, mini pc 2026, análisis mini pc, componentes PC, motion graphics, explicado
"""
with open(os.path.join(OUT, 'descripcion_youtube.md'), 'w') as f:
    f.write(doc)
print(doc)
