"""Pantallas del televisor durante el TORNEO: tabla de posiciones, llaves y marcador en vivo."""
from PIL import Image, ImageDraw
import letreros
from escenario import COLORES, NOMBRES

W, H = 1280, 688
FONDO, BLANCO, DORADO = (10, 20, 45), (240, 240, 240), (245, 200, 40)


def _col(nombre):
    return tuple(int(255 * v) for v in COLORES[NOMBRES.index(nombre)][:3])


def _final(im):
    return im.resize((640, 344))


def pantalla_tabla(tabla, orden, titulo="FASE DE GRUPOS"):
    im = Image.new("RGB", (W, H), FONDO)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 90], fill=(30, 60, 150))
    letreros._centrado(d, 14, f"TORNEO DE TEJO · {titulo}", 54, DORADO, W)
    f = letreros.fuente(40)
    cab = ["Jugador", "PJ", "PG", "PP", "PF", "PC", "Dif", "Moñonas"]
    xs = [130, 520, 610, 700, 800, 910, 1020, 1130]
    for x, c in zip(xs, cab):
        d.text((x, 110), c, font=f, fill=(170, 190, 230))
    for i, j in enumerate(orden):
        y = 170 + i * 80
        t = tabla[j]
        if i < 4:
            d.rectangle([40, y - 6, W - 40, y + 62], fill=(25, 45, 90))
        d.text((60, y), f"{i + 1}.", font=f, fill=BLANCO)
        d.ellipse([130, y + 8, 166, y + 44], fill=_col(j))
        d.text((180, y), j, font=f, fill=BLANCO)
        for x, v in zip(xs[1:], [t["PJ"], t["PG"], t["PP"], t["PF"], t["PC"], f"{t['PF'] - t['PC']:+d}", t["moñonas"]]):
            d.text((x, y), str(v), font=f, fill=BLANCO)
    letreros._centrado(d, H - 50, "Los 4 primeros pasan a semifinales", 30, (170, 190, 230), W)
    return _final(im)


def pantalla_llaves(semis, resultados, final=None, campeon=None):
    """semis: [(a, b), (c, d)]; resultados: {(a, b): (pa, pb)}"""
    im = Image.new("RGB", (W, H), FONDO)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 90], fill=(30, 60, 150))
    letreros._centrado(d, 14, "TORNEO DE TEJO · LLAVES", 54, DORADO, W)
    f = letreros.fuente(40)

    def caja(x, y, a, b, res):
        for k, (n, yy) in enumerate(((a, y), (b, y + 70))):
            d.rectangle([x, yy, x + 400, yy + 60], fill=(25, 45, 90), outline=(90, 110, 170), width=3)
            if n:
                d.ellipse([x + 12, yy + 14, x + 44, yy + 46], fill=_col(n))
                d.text((x + 60, yy + 8), n, font=f, fill=BLANCO)
                if res:
                    d.text((x + 330, yy + 8), str(res[k]), font=f, fill=DORADO)
    for k, (a, b) in enumerate(semis):
        caja(60, 150 + k * 260, a, b, resultados.get((a, b)))
        d.line([460, 215 + k * 260, 560, 215 + k * 260], fill=(90, 110, 170), width=4)
    d.line([560, 215, 560, 475], fill=(90, 110, 170), width=4)
    d.line([560, 345, 640, 345], fill=(90, 110, 170), width=4)
    if final:
        caja(640, 280, final[0], final[1], resultados.get(tuple(final)))
    else:
        caja(640, 280, None, None, None)
    if campeon:
        letreros._centrado(d, H - 90, f"CAMPEÓN: {campeon}", 60, DORADO, W)
    return _final(im)


def pantalla_partido(p):
    """Marcador en vivo de un partido mano a mano, con la greda vista desde arriba."""
    a, b = p["jugadores"]
    im = Image.new("RGB", (W, H), FONDO)
    d = ImageDraw.Draw(im)
    if p.get("celebracion"):
        im = Image.new("RGB", (W, H), DORADO)
        d = ImageDraw.Draw(im)
        letreros._centrado(d, 70, "¡MOÑONA!", 120, (200, 20, 40), W)
        letreros._centrado(d, 230, p["celebracion"], 70, (20, 40, 110), W)
        return _final(im)
    d.rectangle([0, 0, W // 2, 110], fill=_col(a))
    d.rectangle([W // 2, 0, W, 110], fill=_col(b))
    letreros._centrado(d, 8, f"{a}  {p['marcador'][a]}", 60, (255, 255, 255), W // 2)
    d.text((W // 2 + 60, 18), f"{b}  {p['marcador'][b]}", font=letreros.fuente(54), fill=(255, 255, 255))
    letreros._centrado(d, 118, f"{p['ronda']} · Mano {p['mano']} · a {p['meta']} · lanza: {p['turno']}", 32, BLANCO, W)
    cx, cy, esc = W // 2, 340, 340
    d.rectangle([cx - 160, cy - 150, cx + 160, cy + 150], fill=(150, 110, 70))
    d.ellipse([cx - 27, cy - 27, cx + 27, cy + 27], outline=(30, 30, 30), width=5)
    for (x, y), viva in zip(p["mechas_pos"], p["mechas_vivas"]):
        px, py = cx - y * esc, cy - x * esc
        d.polygon([(px, py - 16), (px + 16, py + 12), (px - 16, py + 12)], fill=(250, 250, 250) if viva else (40, 40, 40))
    for nombre, (x, y) in p["tejos"]:
        px, py = cx - y * esc, cy - x * esc
        if abs(px - cx) < 170 and abs(py - cy) < 160:
            d.ellipse([px - 13, py - 13, px + 13, py + 13], fill=_col(nombre), outline=(0, 0, 0), width=2)
    letreros._centrado(d, H - 70, p.get("mensaje", ""), 36, BLANCO, W)
    return _final(im)


def pantalla_jornada(titulo, partidos, mensaje=""):
    """Tres partidos al mismo tiempo: un marcador por partido."""
    im = Image.new("RGB", (W, H), FONDO)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 90], fill=(30, 60, 150))
    letreros._centrado(d, 14, f"TORNEO DE TEJO · {titulo}", 50, DORADO, W)
    f = letreros.fuente(46)
    for k, p in enumerate(partidos):
        y = 120 + k * 160
        a, b = p["jugadores"]
        d.rectangle([40, y, W - 40, y + 130], fill=(25, 45, 90))
        for (n, x0) in ((a, 70), (b, W // 2 + 30)):
            d.ellipse([x0, y + 30, x0 + 46, y + 76], fill=_col(n))
            d.text((x0 + 62, y + 28), f"{n}  {p['marcador'][n]}", font=f, fill=BLANCO)
        estado = "TERMINADO" if p.get("fin") else f"mano {p['mano']}"
        d.text((70, y + 88), estado, font=letreros.fuente(28), fill=(170, 190, 230))
        if p.get("ultimo"):
            d.text((W // 2 + 30, y + 88), p["ultimo"], font=letreros.fuente(28), fill=DORADO)
    letreros._centrado(d, H - 50, mensaje, 32, (170, 190, 230), W)
    return _final(im)
