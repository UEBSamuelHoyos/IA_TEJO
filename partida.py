"""
PARTIDA DE TEJO ENTRE EQUIPOS — aprendizaje por refuerzo MULTIAGENTE.

Dos equipos de 3 robots juegan en la MISMA cancha, por turnos, como en un patio:
    Equipo AZUL:     Azul, Rojo, Verde
    Equipo AMARILLO: Naranja, Morado, Amarillo

Reglas (simplificadas del tejo colombiano):
  * En cada "mano" cada jugador lanza un tejo; los equipos se turnan.
  * Mecha que explota: 3 puntos (cada mecha explota UNA sola vez por mano: si el
    rival ya la reventó, ya no da puntos).
  * Embocinada (el tejo cae dentro del bocín): 6 puntos.  Moñona (embocinada que
    además revienta una mecha): 9 puntos.
  * Al final de la mano, el equipo con el tejo MÁS CERCA del bocín gana la "mano": 1 punto.
  * Gana el primer equipo que llegue a 27 puntos.

Lo que aprenden los agentes es la ESTRATEGIA: a qué apuntarle en cada turno
(bocín o alguna de las 4 mechas) según cómo va la mano: qué mechas siguen vivas,
quién tiene la mano, cuántos tejos quedan y cómo va el marcador. Lo que hace un
equipo cambia lo que le conviene al otro: eso es lo que lo hace multiagente.
"""
import numpy as np

OBJETIVOS = ["bocín", "mecha 1", "mecha 2", "mecha 3", "mecha 4"]
EQUIPOS = {"AZUL": ["Azul", "Rojo", "Verde"], "AMARILLO": ["Naranja", "Morado", "Amarillo"]}
META = 27
N_RASGOS = 11


class Reglas:
    def __init__(self, posiciones_mechas, radio_bocin=0.08, radio_mecha=0.065):
        self.mechas = [np.asarray(p, float) for p in posiciones_mechas]
        self.rb, self.rm = radio_bocin, radio_mecha

    def puntos_tiro(self, caida, vivas):
        """caida: dónde cayó (m desde el bocín) o None si no cayó en la greda."""
        if caida is None:
            return 0, []
        emb = np.linalg.norm(caida) < self.rb
        revienta = [k for k, p in enumerate(self.mechas) if vivas[k] and np.linalg.norm(caida - p) < self.rm]
        if emb and revienta:
            return 9, revienta[:1]
        if emb:
            return 6, []
        if revienta:
            return 3, revienta[:1]
        return 0, []


def rasgos(vivas, mejor_mio, mejor_rival, quedan_mios, quedan_rival, marcador_mio, marcador_rival):
    """Lo que el agente 've' antes de lanzar."""
    tengo_mano = 1.0 if mejor_mio < mejor_rival else 0.0
    return np.array([*vivas, min(mejor_mio, 1.0), min(mejor_rival, 1.0), tengo_mano,
                     quedan_mios / 3, (marcador_mio - marcador_rival) / META, 1.0, quedan_rival / 3][:N_RASGOS], float)


class Politica:
    """Estrategia de un equipo: cada uno de los 3 jugadores es un AGENTE con su propia
    forma de decidir (porque cada uno tiene distinta puntería), pero todos aprenden
    juntos buscando los puntos del EQUIPO."""
    TAM = 3 * len(OBJETIVOS) * N_RASGOS

    def __init__(self, pesos=None):
        self.W = (np.zeros((3, len(OBJETIVOS), N_RASGOS)) if pesos is None
                  else np.asarray(pesos, float).reshape(3, len(OBJETIVOS), N_RASGOS))

    def elegir(self, x, rng, codicioso=False, k=0):
        z = self.W[k] @ x
        z -= z.max()
        p = np.exp(z) / np.exp(z).sum()
        return int(np.argmax(p)) if codicioso else int(rng.choice(len(p), p=p))


class SiempreBocin:
    def elegir(self, x, rng, codicioso=False, k=0):
        return 0


def jugar(politicas, muestras, reglas, rng, codicioso=False, narrar=None):
    """Juega una partida completa. muestras[jugador][objetivo] = lista de caídas
    reales (de la física) de ese jugador apuntando a ese objetivo.
    Devuelve el marcador {equipo: puntos}."""
    marcador = {e: 0 for e in EQUIPOS}
    mano_n = 0
    while max(marcador.values()) < META and mano_n < 40:
        mano_n += 1
        vivas = [1, 1, 1, 1]
        mejor = {e: 9.0 for e in EQUIPOS}
        lanzados = {e: 0 for e in EQUIPOS}
        primero, segundo = ("AZUL", "AMARILLO") if mano_n % 2 else ("AMARILLO", "AZUL")   # se alterna quién abre
        orden = [(e, EQUIPOS[e][k]) for k in range(3) for e in (primero, segundo)]
        for equipo, jugador in orden:
            rival = [e for e in EQUIPOS if e != equipo][0]
            x = rasgos(vivas, mejor[equipo], mejor[rival], 3 - lanzados[equipo], 3 - lanzados[rival],
                       marcador[equipo], marcador[rival])
            obj = politicas[equipo].elegir(x, rng, codicioso, EQUIPOS[equipo].index(jugador))
            opciones = muestras[jugador][OBJETIVOS[obj]]
            caida = opciones[rng.integers(len(opciones))]
            pts, reventadas = reglas.puntos_tiro(caida, vivas)
            for k in reventadas:
                vivas[k] = 0
            marcador[equipo] += pts
            lanzados[equipo] += 1
            if caida is not None:
                mejor[equipo] = min(mejor[equipo], float(np.linalg.norm(caida)))
            if narrar:
                narrar(mano_n, equipo, jugador, OBJETIVOS[obj], caida, pts, dict(marcador))
            if max(marcador.values()) >= META:
                break
        if max(marcador.values()) < META:
            ganador = min(mejor, key=mejor.get)
            if mejor[ganador] < 9:
                marcador[ganador] += 1
    return marcador


def tasa_victorias(pol_a, pol_b, muestras, reglas, rng, n=200):
    gana = 0
    for _ in range(n):
        m = jugar({"AZUL": pol_a, "AMARILLO": pol_b}, muestras, reglas, rng)
        gana += m["AZUL"] > m["AMARILLO"]
    return gana / n
