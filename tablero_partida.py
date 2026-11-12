"""Pantalla del televisor durante la PARTIDA: marcador por equipos y la greda vista
desde arriba, con los tejos de la mano, las mechas vivas/reventadas y el turno."""
import numpy as np
from PIL import Image, ImageDraw
import letreros
from escenario import COLORES, NOMBRES

AZUL_EQ, AMARILLO_EQ = (40, 90, 200), (240, 200, 30)
W, H = 1280, 688          # se dibuja grande y se achica al tamaño del televisor (640 x 344)


def _rgb(c):
    return tuple(int(255 * v) for v in c[:3])


def pantalla_partida(p):
    """p: dict con marcador, mano, turno, tejos [(nombre, (x, y))], mechas_vivas, mensaje, celebracion."""
    im = Image.new("RGB", (W, H), (10, 20, 45))
    d = ImageDraw.Draw(im)
    if p.get("celebracion"):
        im = Image.new("RGB", (W, H), (240, 200, 30))
        d = ImageDraw.Draw(im)
        letreros._centrado(d, 70, "¡MOÑONA!", 120, (200, 20, 40), W)
        letreros._centrado(d, 230, p["celebracion"], 70, (20, 40, 110), W)
        return im.resize((640, 344))
    # marcador
    m = p["marcador"]
    d.rectangle([0, 0, W // 2, 110], fill=AZUL_EQ)
    d.rectangle([W // 2, 0, W, 110], fill=AMARILLO_EQ)
    letreros._centrado(d, 8, f"AZUL  {m['AZUL']}", 64, (255, 255, 255), W // 2)
    d.text((W // 2 + 40, 18), f"AMARILLO  {m['AMARILLO']}", font=letreros.fuente(56), fill=(20, 30, 60))
    letreros._centrado(d, 118, f"Mano {p['mano']}  ·  a 27 puntos  ·  lanza: {p['turno']}", 34, (230, 230, 230), W)
    # greda vista desde arriba (1 m de lado = 340 px)
    cx, cy, esc = W // 2, 330, 340
    d.rectangle([cx - 160, cy - 150, cx + 160, cy + 150], fill=(150, 110, 70))
    d.ellipse([cx - 27, cy - 27, cx + 27, cy + 27], outline=(30, 30, 30), width=5)          # bocín (8 cm)
    for (x, y), viva in zip(p["mechas_pos"], p["mechas_vivas"]):
        px, py = cx - y * esc, cy - x * esc
        d.polygon([(px, py - 16), (px + 16, py + 12), (px - 16, py + 12)],
                  fill=(250, 250, 250) if viva else (40, 40, 40))
    for nombre, (x, y) in p["tejos"]:
        px, py = cx - y * esc, cy - x * esc
        if abs(px - cx) < 170 and abs(py - cy) < 160:
            col = _rgb(COLORES[NOMBRES.index(nombre)])
            d.ellipse([px - 13, py - 13, px + 13, py + 13], fill=col, outline=(0, 0, 0), width=2)
    letreros._centrado(d, H - 70, p.get("mensaje", ""), 36, (255, 255, 255), W)
    return im.resize((640, 344))
