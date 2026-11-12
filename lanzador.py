"""
El LANZADOR: cómo juega tejo cada robot.

En vez de controlar sus 17 articulaciones 50 veces por segundo, el robot decide
4 cosas por lanzamiento, como un jugador de verdad:

    1. cuánto echa el brazo hacia atrás           (grados)
    2. en qué instante suelta el tejo             (decisiones después de empezar el swing)
    3. cuánto gira la cintura                     (grados)
    4. hacia dónde apunta el brazo (de lado)      (grados)
    5. hasta dónde lleva el brazo hacia adelante  (grados: más lejos = más fuerza)

El cuerpo ejecuta el movimiento completo con esas decisiones: agarra el tejo de la
mesita, echa el brazo atrás, espera a estar firme, lanza y suelta.

El robot APRENDE esos 4 valores practicando (ver entrenar_final.py): prueba
combinaciones, mira dónde cae el tejo y se queda con las que más puntos le dan.
"""
import numpy as np
from mundo_tejo import MOTORES

NOMBRES_MOTORES = [n for n, _, _ in MOTORES]
PARAMETROS = ["brazo atrás (°)", "instante de soltar", "giro de cintura (°)", "apuntar de lado (°)",
              "brazo adelante (°)"]
LIMITES = np.array([[0.0, 120.0], [0.0, 11.99], [-40.0, 40.0], [-40.0, 40.0], [-170.0, -60.0]])
PAUSA = 30          # decisiones quieto con el brazo atrás, para lanzar siempre desde firme


def accion_desde_angulos(mundo, i, angulos, agarrar=-1.0, soltar=-1.0):
    """Convierte ángulos deseados (grados) en la decisión de -1 a 1 que entiende el robot."""
    o = np.array([np.radians(angulos.get(n, 0.0)) for n in NOMBRES_MOTORES])
    alto = np.maximum(mundo.lim_alto[i], 1e-6)
    bajo = np.minimum(mundo.lim_bajo[i], -1e-6)
    a = np.where(o >= 0, o / alto, -o / bajo)
    return np.concatenate([np.clip(a, -1, 1), [agarrar, soltar]])


class Lanzador:
    def __init__(self, parametros):
        self.p = np.clip(np.asarray(parametros, float), LIMITES[:, 0], LIMITES[:, 1])
        self.reiniciar()

    def reiniciar(self):
        self.etapa, self.t = "agarrar", 0

    def accion(self, mundo, i):
        atras, soltar_en, cintura, lado, adelante = self.p
        if self.etapa == "agarrar" and mundo.agarrado[i]:
            self.etapa, self.t = "atras", 0
        if self.etapa == "agarrar":
            return accion_desde_angulos(mundo, i, {"hombro_y": 20, "codo": -40, "hombro_x": -50}, agarrar=1)
        postura = {"hombro_x": 0, "abdomen_z": cintura, "hombro_z": lado}
        if self.etapa == "atras":
            self.t += 1
            if self.t > PAUSA:
                self.etapa, self.t = "lanzar", 0
            return accion_desde_angulos(mundo, i, {**postura, "hombro_y": atras})
        # Lanzar: el brazo va adelante con todo y suelta en el instante elegido
        dec = int(soltar_en)
        fraccion = soltar_en - dec
        soltar = 0.301 + 0.699 * fraccion if self.t == dec else -1.0
        self.t += 1
        return accion_desde_angulos(mundo, i, {**postura, "hombro_y": adelante}, soltar=soltar)
