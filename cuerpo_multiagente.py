"""
PARTE B: el cuerpo de cada robot como un EQUIPO DE AGENTES.

Cada parte del cuerpo es un agente que controla solo sus articulaciones:
    pierna derecha  : cadera (adelante/atrás y de lado), rodilla, tobillo
    pierna izquierda: cadera (adelante/atrás y de lado), rodilla, tobillo
    tronco          : cintura (doblar y girar) y el ritmo del movimiento
    brazos          : hombros y codos
Ninguno ve lo que "piensan" los otros: solo comparten el resultado (¿el robot llegó
a la postura que buscaba, quieto y sin caerse?). Tienen que aprender a coordinarse.

Método: coevolución cooperativa. Por turnos, cada agente prueba variaciones de lo
suyo mientras los demás hacen lo mejor que saben hasta ahora, y se queda con las
variaciones que le salen mejor al EQUIPO. Así cada pierna aprende su propio papel
(una avanza y empuja, la otra sostiene), en vez de moverse las dos como una sola.
"""
import numpy as np

AGENTES = {
    "pierna derecha":   ["cadera_y_der", "cadera_x_der", "rodilla_der", "tobillo_der"],
    "pierna izquierda": ["cadera_y_izq", "cadera_x_izq", "rodilla_izq", "tobillo_izq"],
    "tronco":           ["abdomen_y", "abdomen_z", "duracion"],
    "brazos":           ["hombro_y", "codo", "hombro_y_izq", "codo_izq"],
    # el "sentido del equilibrio": cuánto corrigen cadera y tobillos si el tronco se inclina
    "equilibrio":       ["k_cadera", "k_tobillo", "k_lado"],
    # equilibrio por centro de masa ("oído interno"): cuánto corrigen tobillo y cadera de la
    # pierna de apoyo según dónde está y hacia dónde se mueve el centro de masa respecto al pie
    "equilibrio CdM":   ["g_tob_pos", "g_tob_vel", "g_cad_pos", "g_cad_vel", "g_lado_pos", "g_lado_vel"],
}
RANGO = {"cadera_y_der": (-130, 30), "cadera_y_izq": (-130, 30), "cadera_x_der": (-25, 25), "cadera_x_izq": (-25, 25),
         "rodilla_der": (0, 140), "rodilla_izq": (0, 140), "tobillo_der": (-45, 80), "tobillo_izq": (-45, 80),
         "abdomen_y": (-30, 60), "abdomen_z": (-20, 20), "duracion": (25, 80),
         "hombro_y": (-170, 70), "hombro_y_izq": (-170, 70), "codo": (-140, 0), "codo_izq": (-140, 0),
         "k_cadera": (-300, 300), "k_tobillo": (-300, 300), "k_lado": (-300, 300),
         "g_tob_pos": (-300, 300), "g_tob_vel": (-100, 100), "g_cad_pos": (-200, 800), "g_cad_vel": (-100, 200),
         "g_lado_pos": (-300, 400), "g_lado_vel": (-100, 150)}


class Agente:
    """Un agente (una parte del cuerpo) con su propia forma de moverse en cada cuadro clave."""
    def __init__(self, nombre, cuadros, rng, inicio=None, apertura=3):
        self.nombre, self.cuadros, self.rng = nombre, cuadros, rng
        self.claves = AGENTES[nombre]
        lim = np.array([RANGO[c] for c in self.claves] * cuadros, float)
        self.lim = lim
        self.media = lim.mean(1) if inicio is None else np.clip(inicio, lim[:, 0], lim[:, 1])
        self.desv = (lim[:, 1] - lim[:, 0]) / apertura

    def probar(self, n):
        return np.clip(self.media + self.desv * self.rng.standard_normal((n, len(self.media))),
                       self.lim[:, 0], self.lim[:, 1])

    def aprender(self, candidatos, notas, mejores=3):
        el = candidatos[np.argsort(notas)[-mejores:]]
        self.media = el.mean(0)
        self.desv = el.std(0) + (self.lim[:, 1] - self.lim[:, 0]) * 0.01

    def angulos(self, valores, k):
        """Lo que pide este agente en el cuadro clave k."""
        v = valores.reshape(self.cuadros, len(self.claves))[k]
        return dict(zip(self.claves, v))


def juntar(agentes, valores):
    """Une lo que pide cada agente en una secuencia de posturas para todo el cuerpo."""
    cuadros = agentes[0].cuadros
    seq = []
    for k in range(cuadros):
        ang = {}
        for a in agentes:
            ang.update(a.angulos(valores[a.nombre], k))
        dur = int(ang.pop("duracion", 40))
        seq.append((ang, dur))
    return seq


def coevolucionar(agentes, evaluar, rondas, candidatos=8, log=None):
    """evaluar(secuencia) -> (nota, exito). Cada agente mejora mientras los demás usan su mejor forma."""
    mejor = (-np.inf, None, False)
    for r in range(rondas):
        for a in agentes:
            cands = a.probar(candidatos)
            notas = []
            for c in cands:
                valores = {b.nombre: (c if b is a else b.media) for b in agentes}
                nota, ok = evaluar(juntar(agentes, valores))
                notas.append(nota)
                if ok and nota > mejor[0]:
                    mejor = (nota, {k: v.copy() for k, v in valores.items()}, ok)
            a.aprender(cands, notas)
        if log:
            log(r, agentes)
    return mejor


def reflejos(angulos, eje_tronco):
    """Aplica el sentido del equilibrio: si el tronco se va adelante/atrás o de lado, corrige."""
    a = dict(angulos)
    kc, kt, kl = a.pop("k_cadera", 0.0), a.pop("k_tobillo", 0.0), a.pop("k_lado", 0.0)
    adelante, lado = eje_tronco[0], eje_tronco[1]
    for s in ("der", "izq"):
        a[f"cadera_y_{s}"] = a.get(f"cadera_y_{s}", 0.0) + kc * adelante
        a[f"tobillo_{s}"] = a.get(f"tobillo_{s}", 0.0) + kt * adelante
        a[f"cadera_x_{s}"] = a.get(f"cadera_x_{s}", 0.0) + kl * lado
    return a
