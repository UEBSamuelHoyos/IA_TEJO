"""
Un JUGADOR completo: se levanta del piso, se planta en su puesto, agarra el tejo
y lanza. Une lo que aprendió el robot (levantador.py + lanzador.py).
"""
import numpy as np
from mundo_tejo import MESA, Z_TEJO_MESA, Z_CABEZA
from escenario import DISTANCIA
import os
from levantador import Levantador
from levantador_humano import LevantadorHumano
from lanzador import Lanzador, accion_desde_angulos

PLANTARSE = 100        # decisiones acomodándose en su puesto (2 s), hasta quedar bien quieto


class Jugador:
    def __init__(self, params_levantar, params_lanzar, nombre=None):
        # Si existe la forma "como persona" (aprendida por los agentes del cuerpo), se usa esa
        self.levantador = (LevantadorHumano(nombre) if os.path.exists("levantarse_humano.json")
                           else Levantador(params_levantar))
        self.lanzador = Lanzador(params_lanzar)
        self.etapa = "levantarse"

    def empezar(self, mundo, i):
        """Lo acuesta boca abajo en el piso y arranca de nuevo."""
        mundo.acostado_hacia = "frente"
        mundo.pararse_libre = True
        mundo.poner_fase(i, 0, dificultad=1.0)
        mundo._reiniciar(i)
        self.levantador.reiniciar()
        self.lanzador.reiniciar()
        self.etapa, self.t = "levantarse", 0

    def de_pie(self, mundo, i):
        cabeza, derecho, _ = mundo._medidas(i)
        return cabeza > 0.85 * Z_CABEZA and derecho > 0.9

    def accion(self, mundo, i):
        if self.etapa == "levantarse":
            a = self.levantador.accion(mundo, i)
            if self.levantador.termino:
                if not self.de_pie(mundo, i):       # se cayó: vuelve a intentarlo
                    self.empezar(mundo, i)
                    return accion_desde_angulos(mundo, i, {})
                self.etapa, self.t = "plantarse", 0
                mundo.plantar(i, suave=True)        # se acomoda en su puesto
            return a
        if self.etapa == "plantarse":
            self.t += 1
            if self.t >= PLANTARSE:
                mundo.plantar(i, suave=False)       # ya firme
                mundo.poner_fase(i, 4, DISTANCIA)
                # el tejo vuelve a su mesita (por si lo tumbó al levantarse)
                d = mundo.datos
                qt, vt = mundo.qpos_tejo[i], mundo.qvel_tejo[i]
                d.qpos[qt:qt + 3] = [MESA[0], mundo.ys[i] + MESA[1], Z_TEJO_MESA]
                d.qpos[qt + 3:qt + 7] = [1, 0, 0, 0]
                d.qvel[vt:vt + 6] = 0
                mundo.agarrado[i] = mundo.soltado[i] = False
                mundo.decision[i] = 0
                self.etapa = "lanzar"
            return accion_desde_angulos(mundo, i, {})
        return self.lanzador.accion(mundo, i)
