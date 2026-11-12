"""
Levantarse COMO PERSONA, aprendido por el equipo de agentes del cuerpo
(ver cuerpo_multiagente.py). Los movimientos aprendidos están en levantarse_humano.json:

  acostado boca abajo
   -> cuatro apoyos             (se empuja con los brazos y recoge las piernas)
   -> posición de salida        (la pierna DERECHA avanza; la izquierda sostiene con la rodilla)
   -> cuclillas                 (la pierna IZQUIERDA trae el pie junto al otro; las manos sostienen)
   -> peso en los pies          (cola atrás, talones abajo: el peso pasa de las manos a los pies)
   -> de pie                    (las dos piernas empujan; queda de pie solo, sin estar fijo)

Cada paso pasa de una postura a la siguiente SUAVEMENTE, no de golpe.
"""
import json
import numpy as np
from lanzador import accion_desde_angulos


class LevantadorHumano:
    def __init__(self, nombre=None, archivo="levantarse_humano.json", estilos="estilos_levantarse.json"):
        """Si el robot ya aprendió su PROPIA forma (estilos_levantarse.json, de entrenar_estilos.py),
        usa esa; si no, la forma común que aprendió el primer equipo de agentes."""
        import os
        pasos = None
        if nombre and os.path.exists(estilos):
            mios = json.load(open(estilos, encoding="utf-8")).get(nombre)
            if mios:
                pasos = mios["pasos"]
        if pasos is None:
            pasos = json.load(open(archivo, encoding="utf-8"))["pasos"]
        self.secuencia = [(p["angulos"], p["duracion"], p["etapa"]) for p in pasos]
        self.reiniciar()

    def reiniciar(self):
        self.k, self.t, self.previo = 0, 0, {}

    @property
    def termino(self):
        return self.k >= len(self.secuencia)

    @property
    def etapa(self):
        return self.secuencia[min(self.k, len(self.secuencia) - 1)][2]

    def accion(self, mundo, i):
        if self.termino:
            return accion_desde_angulos(mundo, i, {})
        meta, dur, _ = self.secuencia[self.k]
        x = min(1.0, (self.t + 1) / dur)
        x = x * x * (3 - 2 * x)
        a = {c: self.previo.get(c, 0.0) + (meta.get(c, 0.0) - self.previo.get(c, 0.0)) * x
             for c in set(self.previo) | set(meta)}
        self.t += 1
        if self.t >= dur:
            self.previo, self.k, self.t = dict(meta), self.k + 1, 0
        return accion_desde_angulos(mundo, i, a)
