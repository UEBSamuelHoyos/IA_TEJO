"""
Los carteles de las paredes y el televisor del patio de tejo.

MuJoCo no sabe escribir letras dentro de la escena, así que hacemos un truco:
dibujamos cada cartel como una imagen (con la librería Pillow) y la pegamos
como "textura" sobre una superficie de la pared, como si fuera un afiche.
El televisor se vuelve a dibujar cada vez que cambian los números.
"""
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

AMARILLO = (250, 205, 20)
AZUL = (25, 55, 150)
ROJO = (205, 25, 30)
BLANCO = (255, 255, 255)
NEGRO = (15, 15, 20)
VERDE = (60, 210, 90)


def fuente(tamano, italica=False):
    nombres = (["arialbi.ttf", "Arial Bold Italic.ttf", "LiberationSans-BoldItalic.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf"] if italica else [])
    nombres += ["arialbd.ttf", "Arial Bold.ttf", "LiberationSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"]
    for nombre in nombres:
        try:
            return ImageFont.truetype(nombre, tamano)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=tamano)
    except TypeError:
        return ImageFont.load_default()


def _centrado(d, y, texto, tamano, color, ancho):
    f = fuente(tamano)
    w = d.textlength(texto, font=f)
    d.text(((ancho - w) / 2, y), texto, font=f, fill=color)


def pegar_textura(modelo, nombre, imagen):
    """Copia la imagen dentro de la textura del modelo que tiene ese nombre."""
    t = mujoco.mj_name2id(modelo, mujoco.mjtObj.mjOBJ_TEXTURE, nombre)
    w, h, adr = modelo.tex_width[t], modelo.tex_height[t], modelo.tex_adr[t]
    datos = np.asarray(imagen.convert("RGB").resize((w, h)), dtype=np.uint8)
    modelo.tex_data[adr:adr + w * h * 3] = datos.flatten()
    return t


# ------------------------- CARTELES DE LA PARED -------------------------
# Una cervecería inventada, "La Moñona", con el estilo de los afiches de tienda.
AZUL_OSC = (12, 35, 120)
AMBAR = (150, 78, 18)


def texto(im, xy, contenido, tamano, color, borde=0, color_borde=AZUL_OSC, centrado=False,
          inclinar=0.0, italica=True):
    """Escribe texto grueso, con borde y opcionalmente inclinado (como en los afiches)."""
    f = fuente(tamano, italica)
    capa = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(capa)
    x, y = xy
    if centrado:
        x = x - d.textlength(contenido, font=f) / 2
    d.text((x, y), contenido, font=f, fill=color, stroke_width=borde, stroke_fill=color_borde)
    if inclinar:
        capa = capa.transform(capa.size, Image.AFFINE, (1, inclinar, -inclinar * y, 0, 1, 0))
    im.paste(capa, (0, 0), capa)


def gotas(im, n, semilla=1, color=(255, 255, 255, 70)):
    rng = np.random.default_rng(semilla)
    capa = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(capa)
    for _ in range(n):
        x, y = rng.uniform(0, im.size[0]), rng.uniform(0, im.size[1])
        r = rng.uniform(2, 7)
        d.ellipse([x - r, y - r, x + r, y + r], fill=color)
        d.ellipse([x - r * 0.4, y - r * 0.6, x, y - r * 0.2], fill=(255, 255, 255, 140))
    im.paste(capa, (0, 0), capa)


def botella(d, x, y, alto):
    """Una botella de cerveza vista de frente (x, y = base centrada)."""
    a = alto * 0.3
    d.rounded_rectangle([x - a / 2, y - alto * 0.62, x + a / 2, y], radius=a * 0.35, fill=AMBAR)
    d.polygon([(x - a / 2, y - alto * 0.55), (x - a * 0.18, y - alto * 0.78),
               (x + a * 0.18, y - alto * 0.78), (x + a / 2, y - alto * 0.55)], fill=AMBAR)
    d.rectangle([x - a * 0.18, y - alto * 0.95, x + a * 0.18, y - alto * 0.76], fill=AMBAR)
    d.rectangle([x - a * 0.21, y - alto, x + a * 0.21, y - alto * 0.93], fill=AMARILLO)
    d.rectangle([x - a * 0.19, y - alto * 0.86, x + a * 0.19, y - alto * 0.8], fill=AMARILLO)
    d.rectangle([x - a / 2, y - alto * 0.42, x + a / 2, y - alto * 0.15], fill=AMARILLO)
    d.rectangle([x - a / 2, y - alto * 0.33, x + a / 2, y - alto * 0.25], fill=AZUL)
    d.line([x - a * 0.3, y - alto * 0.55, x - a * 0.3, y - alto * 0.05], fill=(255, 210, 140), width=3)


def mural_cerveza():
    """Letrero grande pintado en la pared."""
    im = Image.new("RGB", (1024, 256), AMARILLO)
    d = ImageDraw.Draw(im)
    d.polygon([(30, 70), (990, 40), (1000, 220), (20, 240)], fill=AZUL)
    d.polygon([(40, 80), (980, 52), (985, 70), (45, 98)], fill=(70, 110, 210))
    d.polygon([(380, 0), (650, 0), (640, 58), (390, 66)], fill=ROJO)
    texto(im, (515, 6), "CERVEZA", 44, BLANCO, centrado=True)
    texto(im, (512, 70), "LA MOÑONA", 140, BLANCO, borde=5, centrado=True, inclinar=-0.15)
    return im


def tira_afiches():
    """Tira de afiches pequeños repetidos, como en las tiendas."""
    im = Image.new("RGB", (1536, 256), AZUL)
    d = ImageDraw.Draw(im)
    for k in range(8):
        x0 = k * 192
        d.rectangle([x0 + 4, 4, x0 + 188, 252], fill=(30, 80, 190), outline=(120, 160, 230), width=3)
        botella(d, x0 + 50, 245, 220)
        texto(im, (x0 + 132, 30), "LA", 24, BLANCO, centrado=True, borde=2)
        texto(im, (x0 + 132, 58), "MOÑONA", 22, BLANCO, centrado=True, borde=2)
        texto(im, (x0 + 132, 120), "Colombia", 18, AMARILLO, centrado=True, italica=False)
        texto(im, (x0 + 132, 145), "es tejo", 18, AMARILLO, centrado=True, italica=False)
        texto(im, (x0 + 132, 195), "$2.000", 26, AMARILLO, centrado=True, borde=2)
    gotas(im, 120, 3)
    return im


def cartel_botellas():
    """Afiche con remolinos amarillos, gotas frías y tres botellas."""
    im = Image.new("RGB", (512, 256), AZUL)
    d = ImageDraw.Draw(im)
    for k, (cx, cy, r) in enumerate([(120, 300, 260), (60, 330, 200), (0, 360, 140)]):
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=AMARILLO if k % 2 == 0 else AZUL_OSC, width=26)
    d.polygon([(330, 0), (512, 0), (512, 256), (420, 256)], fill=AMARILLO)
    for k in range(0, 300, 22):
        d.line([(330 + k, 0), (420 + k, 256)], fill=(255, 225, 90), width=6)
    gotas(im, 70, 7)
    for x, h in [(380, 170), (430, 200), (480, 235)]:
        botella(d, x, 252, h)
    texto(im, (30, 30), "LA MOÑONA", 52, BLANCO, borde=3, inclinar=-0.2)
    texto(im, (36, 95), "bien fría", 34, AMARILLO, borde=2, inclinar=-0.2)
    texto(im, (40, 175), "$2.000", 48, AMARILLO, borde=3, inclinar=-0.2)
    return im


def cartel_refajo():
    """Afiche de lata: 'nueva imagen, mismo sabor'."""
    im = Image.new("RGB", (512, 640), AZUL)
    d = ImageDraw.Draw(im)
    for k in range(-640, 640, 90):
        d.line([(k, 640), (k + 640, 0)], fill=(35, 75, 175), width=30)
    d.polygon([(28, 95), (262, 95), (254, 145), (20, 145)], fill=AMARILLO)
    texto(im, (34, 103), "NUEVA IMAGEN", 27, AZUL_OSC, inclinar=-0.15)
    texto(im, (278, 103), "MISMO SABOR", 27, BLANCO, inclinar=-0.15)
    # La lata
    cx, cy = 256, 340
    d.rounded_rectangle([cx - 95, cy - 150, cx + 95, cy + 150], radius=40, fill=(20, 40, 120),
                        outline=(120, 240, 255), width=6)
    d.rectangle([cx - 80, cy - 165, cx + 80, cy - 140], fill=(200, 200, 210))
    texto(im, (cx, cy - 115), "REFAJO", 34, BLANCO, centrado=True, borde=2)
    texto(im, (cx, cy - 60), "LA", 52, AMARILLO, centrado=True, borde=3, inclinar=-0.1)
    texto(im, (cx, cy - 5), "MECHA", 62, AMARILLO, centrado=True, borde=3, inclinar=-0.1)
    texto(im, (cx, cy + 85), "mezcla original", 20, BLANCO, centrado=True, italica=False)
    gotas(im, 60, 11)
    d.rectangle([0, 540, 512, 640], fill=AMARILLO)
    texto(im, (256, 558), "HECHA CON LA MOÑONA", 34, AZUL_OSC, centrado=True)
    texto(im, (256, 598), "COMO NOS GUSTA", 28, AZUL_OSC, centrado=True)
    return im


def cartel_patio():
    im = Image.new("RGB", (512, 256), AZUL)
    d = ImageDraw.Draw(im)
    d.rectangle([8, 8, 504, 248], outline=AMARILLO, width=6)
    _centrado(d, 30, "PATIO DE TEJO", 52, AMARILLO, 512)
    _centrado(d, 95, "EL BOCÍN", 78, BLANCO, 512)
    _centrado(d, 190, "SOCIAL CLUB  ·  DESDE 2026", 26, AMARILLO, 512)
    return im


def cartel_reglas():
    im = Image.new("RGB", (512, 256), AMARILLO)
    d = ImageDraw.Draw(im)
    _centrado(d, 12, "PUNTAJE", 44, AZUL, 512)
    filas = [("Mano", "1"), ("Mecha", "3"), ("Embocinada", "6"), ("Moñona", "9")]
    for k, (n, p) in enumerate(filas):
        y = 70 + k * 44
        d.text((80, y), n, font=fuente(34), fill=AZUL)
        d.text((400, y), p, font=fuente(34), fill=ROJO)
    return im


CARTELES = {"mural_cerveza": mural_cerveza, "tira_afiches": tira_afiches,
            "cartel_botellas": cartel_botellas, "cartel_refajo": cartel_refajo,
            "cartel_patio": cartel_patio, "cartel_reglas": cartel_reglas}


def pintar_carteles(modelo):
    for nombre, dibujar in CARTELES.items():
        pegar_textura(modelo, nombre, dibujar())


# ------------------------------ TELEVISOR ------------------------------
def pantalla_tv(estados, celebracion=None):
    """El televisor: en qué fase va cada robot y cuántos intentos llevan para la moñona."""
    from escenario import COLORES, NOMBRES
    FASES = ["Pararse", "Equilibrio", "Agarrar", "Lanzar", "Moñona"]
    W, H = 640, 344
    if celebracion:
        im = Image.new("RGB", (W, H), AMARILLO)
        d = ImageDraw.Draw(im)
        d.rectangle([0, H - 60, W, H], fill=AZUL)
        d.rectangle([0, H - 70, W, H - 60], fill=ROJO)
        _centrado(d, 40, "¡¡MOÑONA!!", 110, ROJO, W)
        _centrado(d, 175, f"de {celebracion}", 48, AZUL, W)
        _centrado(d, H - 52, "9 PUNTOS", 40, AMARILLO, W)
        return im

    im = Image.new("RGB", (W, H), (10, 20, 45))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 46], fill=AZUL)
    _centrado(d, 7, "¿QUIÉN LLEGA PRIMERO A LA MOÑONA?", 28, AMARILLO, W)
    f_fila, f_peq = fuente(22), fuente(18)
    for k, e in enumerate(estados):
        y = 56 + k * 40
        c = tuple(int(255 * v) for v in COLORES[k % len(COLORES)])
        d.rectangle([14, y + 4, 36, y + 26], fill=c)
        d.text((46, y + 2), NOMBRES[k % len(NOMBRES)], font=f_fila, fill=BLANCO)
        if not e:
            d.text((170, y + 2), "esperando...", font=f_fila, fill=(150, 160, 190))
            continue
        fase = e.get("fase", 0)
        # barrita de progreso por fases
        for f in range(2, 5):
            x0 = 170 + (f - 2) * 56
            d.rectangle([x0, y + 8, x0 + 48, y + 22], fill=VERDE if f < fase else (AMARILLO if f == fase else (50, 60, 90)))
        d.text((350, y + 2), FASES[fase], font=f_fila, fill=AMARILLO)
        if fase == 3:
            detalle = f"cancha {e.get('dist', 0):.1f} m"
        elif fase == 4:
            detalle = f"{e.get('mononas', 0)} moñonas"
        elif fase == 0:
            detalle = f"cuerda {100 * (1 - e.get('dificultad', 0)):.0f}%"
        else:
            detalle = f"{100 * e.get('tasa', 0):.0f}% bien"
        d.text((480, y + 5), detalle, font=f_peq, fill=BLANCO)
    return im
