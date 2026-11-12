"""
PARTIDA DE TEJO: Equipo AZUL (Azul, Rojo, Verde) contra Equipo AMARILLO
(Naranja, Morado, Amarillo), con la estrategia que aprendieron jugando entre ellos
(estrategias.json, creado con entrenar_partida.py).

En cada turno el jugador mira cómo va la mano (qué mechas siguen vivas, quién
tiene la mano, el marcador), decide a qué apuntarle y lanza con su propio brazo
(física real). El televisor muestra el marcador y la greda vista desde arriba
con los tejos de cada jugador.

    py ver_partida.py
"""
import json, os, sys, time
import numpy as np
import ver
from escenario import NOMBRES, DISTANCIA
from lanzador import Lanzador, accion_desde_angulos
from partida import Politica, Reglas, rasgos, EQUIPOS, OBJETIVOS, META
import letreros, tablero_partida

PULSO = np.array([1.5, 0.03, 0.4, 0.4, 1.5])


class VentanaPartida(ver.Ventana):
    def __init__(self):
        for f in ("lanzadores.json", "estrategias.json", "muestras_tiros.json"):
            if not os.path.exists(f):
                sys.exit(f"Falta {f} en esta carpeta.")
        self.datos = json.load(open("lanzadores.json", encoding="utf-8"))
        est = json.load(open("estrategias.json"))
        self.pols = {e: Politica(est[e]) for e in EQUIPOS}
        mech = json.load(open("muestras_tiros.json"))["mechas"]
        self.mechas_pos = [mech[f"mecha {k}"] for k in range(1, 5)]
        self.reglas = Reglas(self.mechas_pos)
        self.rng = np.random.default_rng()
        self.p = {"marcador": {e: 0 for e in EQUIPOS}, "mano": 0, "turno": "", "tejos": [],
                  "mechas_pos": self.mechas_pos, "mechas_vivas": [1] * 4, "mensaje": "¡Empieza la partida!"}
        super().__init__()

    def _trabajador(self):
        ultimo = None
        while self.vivo:
            celebra = self.celebrado_por if time.time() < self.celebrando_hasta else None
            clave = (celebra, json.dumps(self.p, default=str))
            if clave != ultimo:
                ultimo = clave
                self.tv_imagen_nueva = tablero_partida.pantalla_partida({**self.p, "celebracion": celebra})
            time.sleep(0.3)

    def _nueva_mano(self):
        self.p["mano"] += 1
        self.p["tejos"], self.p["mechas_vivas"] = [], [1] * 4
        self.mejor = {e: 9.0 for e in EQUIPOS}
        self.lanzados = {e: 0 for e in EQUIPOS}
        a, b = ("AZUL", "AMARILLO") if self.p["mano"] % 2 else ("AMARILLO", "AZUL")
        self.cola = [(e, EQUIPOS[e][k]) for k in range(3) for e in (a, b)]

    def _siguiente_turno(self):
        m = self.mundo
        if not self.cola:                                   # fin de la mano: punto de la mano
            g = min(self.mejor, key=self.mejor.get)
            if self.mejor[g] < 9:
                self.p["marcador"][g] += 1
                self.p["mensaje"] = f"La mano es para el equipo {g} (+1)"
            if max(self.p["marcador"].values()) >= META:
                return None
            self._nueva_mano()
        equipo, jugador = self.cola.pop(0)
        rival = [e for e in EQUIPOS if e != equipo][0]
        x = rasgos(self.p["mechas_vivas"], self.mejor[equipo], self.mejor[rival], 3 - self.lanzados[equipo],
                   3 - self.lanzados[rival], self.p["marcador"][equipo], self.p["marcador"][rival])
        obj = OBJETIVOS[self.pols[equipo].elegir(x, self.rng, True, EQUIPOS[equipo].index(jugador))]
        params = np.array(self.datos[jugador]["punteria"][obj]["parametros"]) + PULSO * self.rng.standard_normal(5)
        i = NOMBRES.index(jugador)
        m.poner_fase(i, 4, DISTANCIA)
        m._reiniciar(i)
        self.p["turno"] = f"{jugador} ({equipo}) apunta a: {obj}"
        return equipo, jugador, i, Lanzador(params)

    def correr(self):
        m = self.mundo
        for i in range(m.n):
            m.poner_fase(i, 4, DISTANCIA)
        m.reset()
        self._nueva_mano()
        turno = self._siguiente_turno()
        anotado = False
        while self.visor.is_running() and turno:
            equipo, jugador, i, lanzador = turno
            acciones = np.stack([lanzador.accion(m, k) if k == i else accion_desde_angulos(m, k, {})
                                 for k in range(m.n)])
            _, _, hecho, infos = m.step(acciones)
            if m.soltado[i] and not anotado:
                # Apenas suelta el tejo se calcula dónde va a caer (igual que en el entrenamiento);
                # el tejo sigue volando en la pantalla y el punto se anota al caer.
                anotado = True
                donde, pos = m.predecir_caida(i)
                c0 = m._centro_cancha(i) + m.off_bocin
                self._pendiente = np.array(pos[:2] - c0[:2]) if donde == "greda" else None
            info = infos[i]
            if info.get("resultado"):
                caida = self._pendiente
                pts, rev = self.reglas.puntos_tiro(caida, self.p["mechas_vivas"])
                for k in rev:
                    self.p["mechas_vivas"][k] = 0
                self.p["marcador"][equipo] += pts
                self.lanzados[equipo] += 1
                if caida is not None:
                    self.p["tejos"].append((jugador, caida.tolist()))
                    self.mejor[equipo] = min(self.mejor[equipo], float(np.linalg.norm(caida)))
                nombre = {9: "¡MOÑONA!", 6: "¡Embocinada!", 3: "¡Mecha!"}.get(pts, "en la greda" if caida is not None else "afuera")
                self.p["mensaje"] = f"{jugador}: {nombre} (+{pts})" if pts else f"{jugador}: {nombre}"
                if pts == 9:
                    self.celebrado_por, self.celebrando_hasta = jugador, time.time() + 3
            if hecho[i]:
                turno = self._siguiente_turno()
                anotado = False
        g = max(self.p["marcador"], key=self.p["marcador"].get)
        self.p["mensaje"] = f"¡GANA EL EQUIPO {g}!"
        time.sleep(1)
        self.vivo = False


if __name__ == "__main__":
    print(__doc__)
    try:
        VentanaPartida().correr()
    except KeyboardInterrupt:
        pass
