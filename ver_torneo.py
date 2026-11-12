"""
TORNEO INDIVIDUAL DE TEJO, COMPLETO EN 3D.

  1. Los 6 robots arrancan en el piso y se levantan como persona.
  2. FASE DE GRUPOS en 5 jornadas: en cada jornada se juegan 3 partidas AL MISMO
     TIEMPO (los 6 robots lanzan a la vez, cada uno en su cancha). Entre jornadas,
     el televisor muestra la tabla.
  3. Los 4 primeros: SEMIFINALES, TERCER PUESTO y FINAL, uno por uno.
Cuando un tejo pega en una mecha, la mecha ESTALLA (y queda quemada hasta que
termine la mano). Barra espaciadora: más velocidad.

    py ver_torneo.py
"""
import json, os, sys, time
import numpy as np
import mujoco
import ver
from escenario import NOMBRES, DISTANCIA
from lanzador import Lanzador, accion_desde_angulos
from partida import rasgos, OBJETIVOS
import torneo, tablero_torneo
from jugador import Jugador

PULSO = np.array([1.5, 0.03, 0.4, 0.4, 1.5])
DURA_EXPLOSION = 1.2


class Partido:
    """Un partido mano a mano: decide quién lanza y a qué apunta, y lleva el marcador."""
    def __init__(self, a, b, pols, rng):
        self.a, self.b, self.pols, self.rng = a, b, pols, rng
        self.marcador, self.mononas = {a: 0, b: 0}, {a: 0, b: 0}
        self.mano, self.cola, self.fin, self.ultimo = 0, [], False, ""
        self.tejos, self.vivas = [], [1] * 4
        self._nueva_mano()

    def _nueva_mano(self):
        self.mano += 1
        p, s = (self.a, self.b) if self.mano % 2 else (self.b, self.a)
        self.cola = [(j, k) for k in range(3) for j in (p, s)]
        self.mejor, self.lanzados = {self.a: 9.0, self.b: 9.0}, {self.a: 0, self.b: 0}
        self.tejos, self.vivas = [], [1] * 4
        self.mano_nueva = True

    def siguiente(self):
        """-> (jugador, objetivo) o None si el partido terminó."""
        if self.fin:
            return None
        if not self.cola:
            g = min(self.mejor, key=self.mejor.get)
            if self.mejor[g] < 9:
                self.marcador[g] += 1
                self.ultimo = f"mano para {g}"
            if max(self.marcador.values()) >= torneo.META:
                self.fin = True
                return None
            self._nueva_mano()
        yo, k = self.cola.pop(0)
        rival = self.b if yo == self.a else self.a
        x = rasgos(self.vivas, self.mejor[yo], self.mejor[rival], 3 - self.lanzados[yo], 3 - self.lanzados[rival],
                   self.marcador[yo], self.marcador[rival])
        return yo, OBJETIVOS[self.pols[yo].elegir(x, self.rng, True, k)]

    def anotar(self, yo, caida, reglas):
        pts, rev = reglas.puntos_tiro(caida, self.vivas)
        for m in rev:
            self.vivas[m] = 0
        self.marcador[yo] += pts
        self.mononas[yo] += pts == 9
        self.lanzados[yo] += 1
        if caida is not None:
            self.tejos.append((yo, caida.tolist()))
            self.mejor[yo] = min(self.mejor[yo], float(np.linalg.norm(caida)))
        nombre = {9: "¡MOÑONA!", 6: "¡Embocinada!", 3: "¡Mecha!"}.get(pts, "en la greda" if caida is not None else "afuera")
        self.ultimo = f"{yo}: {nombre}"
        if max(self.marcador.values()) >= torneo.META:
            self.fin = True
        return pts, rev

    def resultado(self):
        return {**self.marcador, "mononas": dict(self.mononas)}

    def ganador(self):
        return max(self.marcador, key=self.marcador.get)

    def vista(self, ronda=""):
        return {"tipo": "partido", "jugadores": [self.a, self.b], "marcador": dict(self.marcador), "mano": self.mano,
                "meta": torneo.META, "ronda": ronda, "turno": "", "tejos": list(self.tejos),
                "mechas_pos": None, "mechas_vivas": list(self.vivas), "mensaje": self.ultimo, "fin": self.fin,
                "ultimo": self.ultimo}


def jornadas():
    """Todos contra todos en 5 jornadas de 3 partidos (método del círculo)."""
    j = list(torneo.JUGADORES)
    rondas = []
    for _ in range(5):
        rondas.append([(j[k], j[5 - k]) for k in range(3)])
        j = [j[0]] + [j[-1]] + j[1:-1]
    return rondas


class VentanaTorneo(ver.Ventana):
    def __init__(self):
        for f in ("lanzadores.json", "estrategias_torneo.json", "muestras_tiros.json"):
            if not os.path.exists(f):
                sys.exit(f"Falta {f} en esta carpeta.")
        self.datos = json.load(open("lanzadores.json", encoding="utf-8"))
        self.pols = torneo.cargar_estrategias()
        self.muestras, self.reglas = torneo.cargar()
        mech = json.load(open("muestras_tiros.json"))["mechas"]
        self.mechas_pos = [mech[f"mecha {k}"] for k in range(1, 5)]
        self.rng = np.random.default_rng()
        self.pantalla, self.explosiones = None, []
        super().__init__()
        m = self.mundo
        self.id_mecha = {(i, k): mujoco.mj_name2id(m.modelo, mujoco.mjtObj.mjOBJ_GEOM, f"mecha_{i}_{k + 1}")
                         for i in range(m.n) for k in range(4)}
        self.mat_mecha = {c: int(m.modelo.geom_matid[g]) for c, g in self.id_mecha.items()}

    # ---------- televisor ----------
    def _trabajador(self):
        ultimo = None
        while self.vivo:
            p = self.pantalla
            if p is not None:
                celebra = self.celebrado_por if time.time() < self.celebrando_hasta else None
                clave = repr(p) + str(celebra)
                if clave != ultimo:
                    ultimo = clave
                    t = p["tipo"]
                    if t == "tabla":
                        img = tablero_torneo.pantalla_tabla(p["tabla"], p["orden"], p.get("titulo", "FASE DE GRUPOS"))
                    elif t == "llaves":
                        img = tablero_torneo.pantalla_llaves(p["semis"], p["resultados"], p.get("final"), p.get("campeon"))
                    elif t == "jornada":
                        img = tablero_torneo.pantalla_jornada(p["titulo"], p["partidos"], p.get("mensaje", ""))
                    else:
                        img = tablero_torneo.pantalla_partido({**p, "mechas_pos": self.mechas_pos, "celebracion": celebra})
                    self.tv_imagen_nueva = img
            time.sleep(0.3)

    # ---------- mechas que estallan ----------
    def quemar(self, i, k, quemada=True):
        g = self.id_mecha[(i, k)]
        mod = self.mundo.modelo
        if quemada:
            mod.geom_matid[g] = -1
            mod.geom_rgba[g] = [0.08, 0.06, 0.05, 1]
        else:
            mod.geom_matid[g] = self.mat_mecha[(i, k)]

    def estallar(self, i, k):
        pos = self.mundo.datos.geom_xpos[self.id_mecha[(i, k)]].copy()
        dirs = self.rng.normal(size=(28, 3))
        dirs[:, 2] = np.abs(dirs[:, 2]) + 0.6
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        self.explosiones.append((pos, self.mundo.datos.time, dirs, self.rng.uniform(0.6, 1.4, 28)))

    def dibujar_extra(self, bolita):
        ahora = self.mundo.datos.time
        vivas = []
        for pos, t0, dirs, vel in self.explosiones:
            t = ahora - t0
            if t > DURA_EXPLOSION:
                continue
            vivas.append((pos, t0, dirs, vel))
            if t < 0.25:                                            # destello
                bolita(pos, 0.08 + 1.2 * t, (1.0, 0.95, 0.6, 0.9 * (1 - t / 0.25)))
            for d, v in zip(dirs, vel):                              # chispas
                if t < 0.7:
                    p = pos + d * v * 1.6 * t - np.array([0, 0, 2.0 * t * t])
                    color = (1.0, 0.85 - 0.6 * t, 0.2 * (1 - t), 1 - t / 0.7)
                    bolita(p, 0.025, color)
            if t > 0.2:                                             # humo
                for h in range(3):
                    bolita(pos + [0.05 * (h - 1), 0, 0.2 + 0.5 * (t - 0.2) + 0.08 * h], 0.08 + 0.15 * (t - 0.2),
                           (0.35, 0.33, 0.3, 0.45 * (1 - t / DURA_EXPLOSION)))
        self.explosiones = vivas

    # ---------- escenas ----------
    def esperar(self, segundos):
        m = self.mundo
        fin = m.datos.time + segundos
        while self.visor.is_running() and m.datos.time < fin:
            m.step(np.stack([accion_desde_angulos(m, k, {}) for k in range(m.n)]))

    def levantarse(self, nombres):
        m = self.mundo
        idx = [NOMBRES.index(n) for n in nombres]
        jug = {i: Jugador(self.datos[NOMBRES[i]]["pararse"], self.datos[NOMBRES[i]]["parametros"], NOMBRES[i])
               for i in idx}
        for i in idx:
            jug[i].empezar(m, i)
        listos, limite = set(), m.datos.time + 90
        while self.visor.is_running() and len(listos) < len(idx) and m.datos.time < limite:
            acc = []
            for k in range(m.n):
                if k in jug and k not in listos:
                    acc.append(jug[k].accion(m, k))
                    if jug[k].etapa == "lanzar":
                        listos.add(k)
                else:
                    acc.append(accion_desde_angulos(m, k, {}))
            m.step(np.stack(acc))
        for i in idx:
            m.poner_fase(i, 4, DISTANCIA)

    def jugar(self, partidos, titulo, uno_solo=False):
        """Juega uno o varios partidos AL MISMO TIEMPO en 3D; cada robot lanza en su cancha."""
        m = self.mundo
        activo = {}            # carril -> [partido, jugador, lanzador, caida, anotado]

        def mostrar():
            if uno_solo:
                v = partidos[0].vista(titulo)
                if activo:
                    yo = next(iter(activo.values()))[1]
                    v["turno"] = yo
                self.pantalla = v
            else:
                self.pantalla = {"tipo": "jornada", "titulo": titulo, "partidos": [p.vista() for p in partidos],
                                 "mensaje": "3 partidos al mismo tiempo, cada robot en su cancha"}

        for p in partidos:
            p.mano_nueva = False
        mostrar()
        while self.visor.is_running():
            for p in partidos:                      # cada partido sin tiro en curso pide el siguiente
                if any(a[0] is p for a in activo.values()) or p.fin:
                    continue
                antes = p.mano
                sig = p.siguiente()
                if p.mano != antes:                 # mano nueva: mechas como nuevas en las dos canchas
                    for j in (p.a, p.b):
                        for k in range(4):
                            self.quemar(NOMBRES.index(j), k, False)
                if sig is None:
                    continue
                yo, obj = sig
                i = NOMBRES.index(yo)
                params = np.array(self.datos[yo]["punteria"][obj]["parametros"]) + PULSO * self.rng.standard_normal(5)
                m.poner_fase(i, 4, DISTANCIA)
                m._reiniciar(i)
                activo[i] = [p, yo, Lanzador(params), None, False]
                mostrar()
            if not activo:
                break
            acc = np.stack([activo[k][2].accion(m, k) if k in activo else accion_desde_angulos(m, k, {})
                            for k in range(m.n)])
            _, _, hecho, _ = m.step(acc)
            for i in list(activo):
                a = activo[i]
                if m.soltado[i] and not a[4]:
                    a[4] = True
                    donde, pos = m.predecir_caida(i)
                    c0 = m._centro_cancha(i) + m.off_bocin
                    a[3] = np.array(pos[:2] - c0[:2]) if donde == "greda" else None
                if m.caido[i] is not None and a[4] and not a[3] is None and len(a) == 5:
                    a.append("cayó")                 # el tejo ya tocó la greda: ahora estalla (si pegó)
                    p, yo = a[0], a[1]
                    pts, rev = p.anotar(yo, a[3], self.reglas)
                    for k in rev:
                        self.estallar(i, k)
                        for j in (p.a, p.b):
                            self.quemar(NOMBRES.index(j), k)
                    if pts == 9:
                        self.celebrado_por, self.celebrando_hasta = yo, time.time() + 3
                    mostrar()
                if hecho[i]:
                    if len(a) == 5:                  # no alcanzó a tocar (cayó afuera): se anota igual
                        a[0].anotar(a[1], a[3], self.reglas)
                        mostrar()
                    del activo[i]
        mostrar()
        self.esperar(3)
        return [p.resultado() for p in partidos]

    def correr(self):
        m = self.mundo
        for i in range(m.n):
            m.poner_fase(i, 4, DISTANCIA)
        m.reset()
        self.pantalla = {"tipo": "tabla", "tabla": torneo.tabla_vacia(), "orden": list(torneo.JUGADORES),
                         "titulo": "¡EMPIEZA EL TORNEO!"}
        self.levantarse(list(NOMBRES[:m.n]))
        tabla = torneo.tabla_vacia()
        for n, ronda in enumerate(jornadas()):
            partidos = [Partido(a, b, self.pols, self.rng) for a, b in ronda]
            res = self.jugar(partidos, f"JORNADA {n + 1} DE 5")
            for (a, b), r in zip(ronda, res):
                torneo.anotar(tabla, a, b, r)
                print(f"  Jornada {n + 1}: {a:9s} {r[a]:2d} - {r[b]:2d} {b}", flush=True)
            orden = torneo.ordenar(tabla)
            self.pantalla = {"tipo": "tabla", "tabla": tabla, "orden": orden, "titulo": f"TABLA tras jornada {n + 1}"}
            self.esperar(6)
        semis = [(orden[0], orden[3]), (orden[1], orden[2])]
        res, gan, per = {}, [], []
        for k, (a, b) in enumerate(semis):
            self.pantalla = {"tipo": "llaves", "semis": semis, "resultados": dict(res)}
            self.esperar(5)
            self.levantarse([a, b])
            r = self.jugar([Partido(a, b, self.pols, self.rng)], f"Semifinal {k + 1}", uno_solo=True)[0]
            res[(a, b)] = (r[a], r[b])
            print(f"  Semifinal {k + 1}: {a} {r[a]} - {r[b]} {b}", flush=True)
            g, q = (a, b) if r[a] > r[b] else (b, a)
            gan.append(g)
            per.append(q)
        self.pantalla = {"tipo": "llaves", "semis": semis, "resultados": dict(res), "final": gan}
        self.esperar(5)
        self.levantarse(per)
        r = self.jugar([Partido(per[0], per[1], self.pols, self.rng)], "Tercer puesto", uno_solo=True)[0]
        print(f"  Tercer puesto: {per[0]} {r[per[0]]} - {r[per[1]]} {per[1]}", flush=True)
        self.levantarse(gan)
        r = self.jugar([Partido(gan[0], gan[1], self.pols, self.rng)], "FINAL", uno_solo=True)[0]
        res[tuple(gan)] = (r[gan[0]], r[gan[1]])
        campeon = gan[0] if r[gan[0]] > r[gan[1]] else gan[1]
        print(f"  FINAL: {gan[0]} {r[gan[0]]} - {r[gan[1]]} {gan[1]}\n\n🏆 CAMPEÓN: {campeon}", flush=True)
        self.pantalla = {"tipo": "llaves", "semis": semis, "resultados": dict(res), "final": gan, "campeon": campeon}
        self.esperar(15)
        self.vivo = False


if __name__ == "__main__":
    print(__doc__)
    try:
        VentanaTorneo().correr()
    except KeyboardInterrupt:
        pass
