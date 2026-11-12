"""
El LEVANTADOR: cómo se para cada robot desde el piso (empieza acostado boca abajo).

Como un entrenador que le dice "primero recoge la cadera, luego empuja con los
brazos, trae las rodillas, ponte en cuclillas y párate", el robot sigue 4 POSTURAS
CLAVE, pero los ÁNGULOS exactos y cuánto tiempo sostener cada una los descubre él
practicando (ver entrenar_final.py). Al final se endereza del todo.

Cada postura tiene 7 números: cintura, cadera, rodillas, tobillos, hombros, codos
(los dos lados iguales) y la duración. 4 posturas = 28 números.
"""
import numpy as np
from lanzador import accion_desde_angulos

POSTURAS = 4
NOMBRES_POSTURA = ["cintura", "cadera", "rodillas", "tobillos", "hombros", "codos", "duración"]
#                cintura     cadera      rodillas   tobillos   hombros      codos       duración
LIMITES_TODO = np.array([
    [[-30, 20], [-110, -40], [0, 60],   [0, 45],    [-30, 40],   [-60, 0],    [5, 30]],   # 1. recoger cadera y apoyarse
    [[20, 60],  [-20, 30],   [0, 60],   [-30, 10],  [-120, -40], [-140, -60], [15, 40]],  # 2. empujar con los brazos
    [[0, 60],   [-40, 30],   [20, 80],  [-30, 10],  [-60, 30],   [-140, -60], [15, 40]],  # 3. traer las rodillas
    [[30, 60],  [-110, -60], [60, 120], [-45, -10], [-130, -60], [-120, -40], [15, 40]],  # 4. cuclillas
], float).reshape(-1, 2)
ENDEREZARSE = 100    # decisiones con la postura final (derechito) para quedar firme


def posturas(parametros):
    p = np.clip(np.asarray(parametros, float), LIMITES_TODO[:, 0], LIMITES_TODO[:, 1]).reshape(POSTURAS, 7)
    lista = []
    for a, c, r, t, h, co, dur in p:
        angulos = {"abdomen_y": a, "cadera_y_der": c, "cadera_y_izq": c, "rodilla_der": r, "rodilla_izq": r,
                   "tobillo_der": t, "tobillo_izq": t, "hombro_y": h, "hombro_y_izq": h, "codo": co, "codo_izq": co}
        lista.append((angulos, int(dur)))
    return lista + [({}, ENDEREZARSE)]


class Levantador:
    def __init__(self, parametros):
        self.secuencia = posturas(parametros)
        self.reiniciar()

    def reiniciar(self):
        self.k, self.t = 0, 0

    @property
    def termino(self):
        return self.k >= len(self.secuencia)

    def accion(self, mundo, i):
        if self.termino:
            return accion_desde_angulos(mundo, i, {})
        angulos, dur = self.secuencia[self.k]
        self.t += 1
        if self.t >= dur:
            self.k, self.t = self.k + 1, 0
        return accion_desde_angulos(mundo, i, angulos)
