"""
PUNTERÍA: aprender a apuntar a CUALQUIER punto de la greda, no solo al bocín.

Para jugar una partida de verdad, un robot a veces quiere apuntarle a una mecha,
otras veces quedar cerca del bocín para ganar la "mano", o tapar al rival. Por
eso cada robot aprende cómo se mueve el punto donde cae su tejo cuando cambia un
poquito su lanzamiento (cuánto echa el brazo atrás, cuánto gira la cintura, hacia
dónde apunta el brazo, con cuánta fuerza). Con eso puede "apuntar".
"""
import numpy as np
from mundo_tejo import MundoTejo
from escenario import DISTANCIA
from lanzador import Lanzador, LIMITES

CONTINUOS = [0, 2, 3, 4]       # parámetros que se ajustan suavemente (el instante de soltar no)
PASOS = np.array([3.0, 0.0, 1.0, 2.0, 3.0])


class Simulador:
    """Lanza en el MISMO patio de la partida (6 robots, el escenario completo) desde
    el carril del robot 'i'; devuelve dónde cae el tejo medido desde el bocín:
    (adelante/atrás, izquierda/derecha) en metros.
    (Un lanzamiento es tan sensible que hasta la cantidad de cosas en la simulación
    lo cambia unos centímetros; por eso se practica en el mismo patio donde se juega.)"""
    def __init__(self, i=0):
        from lanzador import accion_desde_angulos
        self.quieto = accion_desde_angulos
        self.i = i
        self.m = MundoTejo(6)
        for k in range(6):
            self.m.poner_fase(k, 4, DISTANCIA)
        self.m.examen = True
        self.m.reset()
        c0 = self.m._centro_cancha(i) + self.m.off_bocin
        self.bocin = np.array(c0[:2])

    def lanzar(self, parametros):
        m, i = self.m, self.i
        jugador = Lanzador(parametros)
        m._reiniciar(i)
        for _ in range(400):
            acciones = np.stack([jugador.accion(m, k) if k == i else self.quieto(m, k, {}) for k in range(6)])
            m.step(acciones)
            if m.soltado[i]:
                donde, pos = m.predecir_caida(i)
                return (np.array(pos[:2]) - self.bocin), donde
        return None, None


def aprender_punteria(sim, params, repeticiones=3):
    """Mide cómo cambia el punto de caída con cada parámetro (derivadas)."""
    params = np.asarray(params, float)
    base = np.mean([sim.lanzar(params)[0] for _ in range(repeticiones)], axis=0)
    J = np.zeros((2, len(CONTINUOS)))
    for k, j in enumerate(CONTINUOS):
        mas, menos = params.copy(), params.copy()
        mas[j] += PASOS[j]
        menos[j] -= PASOS[j]
        pm = np.mean([sim.lanzar(mas)[0] for _ in range(repeticiones)], axis=0)
        pn = np.mean([sim.lanzar(menos)[0] for _ in range(repeticiones)], axis=0)
        J[:, k] = (pm - pn) / (2 * PASOS[j])
    return base, J


def apuntar(params, base, J, objetivo, suavidad=0.05):
    """Parámetros de lanzamiento para que el tejo caiga en 'objetivo' (metros desde el bocín)."""
    params = np.asarray(params, float).copy()
    falta = np.asarray(objetivo, float) - base
    # cambio más pequeño posible que mueve el punto de caída lo que falta
    dp = J.T @ np.linalg.solve(J @ J.T + suavidad * np.eye(2), falta)
    params[CONTINUOS] += dp
    return np.clip(params, LIMITES[:, 0], LIMITES[:, 1])


def objetivos(sim):
    """Los puntos a los que un jugador puede apuntar, medidos desde el bocín."""
    m = sim.m
    c0 = m._centro_cancha(sim.i)
    mechas = [np.array((c0 + o)[:2]) - sim.bocin for o in m.off_mechas]
    return {"bocín": np.zeros(2), "mecha 1": mechas[0], "mecha 2": mechas[1],
            "mecha 3": mechas[2], "mecha 4": mechas[3], "tapar (corto)": np.array([-0.30, 0.0])}


def tabla_de_punteria(sim, params, iteraciones=3, repeticiones=3):
    """Para cada objetivo, ajusta el lanzamiento practicando hasta caer ahí.
    Devuelve {objetivo: (parámetros, error medio, dispersión)}."""
    base, J = aprender_punteria(sim, params)
    tabla = {}
    for nombre, obj in objetivos(sim).items():
        q, meta = apuntar(params, base, J, obj), obj.copy()
        for _ in range(iteraciones):
            caidas = np.array([sim.lanzar(q)[0] for _ in range(repeticiones)])
            meta = meta + (obj - caidas.mean(0))          # corrige lo que le faltó
            q = apuntar(params, base, J, meta)
        caidas = np.array([sim.lanzar(q)[0] for _ in range(4)])
        tabla[nombre] = (q, float(np.linalg.norm(caidas.mean(0) - obj)), float(caidas.std(0).mean()))
    return tabla
