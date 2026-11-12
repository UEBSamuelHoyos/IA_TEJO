"""
TORNEO INDIVIDUAL DE TEJO — los 6 robots, cada uno por su cuenta (multiagente).

  * Fase de grupos: todos contra todos (15 partidas mano a mano).
  * Los 4 mejores de la tabla pasan a semifinales (1.º vs 4.º, 2.º vs 3.º).
  * Final y partido por el tercer puesto.

Partida mano a mano: en cada mano cada jugador lanza 3 tejos, alternándose (abre uno
y en la siguiente mano abre el otro). Mecha 3, embocinada 6, moñona 9, la mano 1
(el tejo más cerca del bocín). Cada mecha revienta una sola vez por mano. Gana el
primero que llegue a 21.

Cada robot tiene su PROPIA estrategia (a qué apuntarle en cada tiro según cómo va la
mano), aprendida jugando contra los otros 5 (autojuego con el Método de Entropía
Cruzada): mientras uno practica contra los demás, los demás también van cambiando.

    py torneo.py --entrenar     -> aprende las estrategias (1 o 2 minutos)
    py torneo.py                -> simula un torneo completo en la terminal
    py ver_torneo.py            -> el torneo en 3D (semifinales y final en la cancha)
"""
import json, sys, time
import numpy as np
from partida import Politica, SiempreBocin, Reglas, rasgos, OBJETIVOS

JUGADORES = ["Azul", "Rojo", "Verde", "Naranja", "Morado", "Amarillo"]
META = 21


def cargar():
    datos = json.load(open("muestras_tiros.json"))
    muestras = {j: {o: [None if c is None else np.array(c) for c in cs] for o, cs in objs.items()}
                for j, objs in datos["muestras"].items()}
    return muestras, Reglas([datos["mechas"][f"mecha {k}"] for k in range(1, 5)])


def jugar(a, b, pols, muestras, reglas, rng, codicioso=False, narrar=None, meta=META):
    """Partida mano a mano entre los jugadores a y b. Devuelve {a: puntos, b: puntos, 'mononas': {...}}."""
    marcador, mononas, mano = {a: 0, b: 0}, {a: 0, b: 0}, 0
    while max(marcador.values()) < meta and mano < 40:
        mano += 1
        primero, segundo = (a, b) if mano % 2 else (b, a)
        vivas, mejor, lanzados = [1, 1, 1, 1], {a: 9.0, b: 9.0}, {a: 0, b: 0}
        for k in range(3):
            for yo in (primero, segundo):
                rival = b if yo == a else a
                x = rasgos(vivas, mejor[yo], mejor[rival], 3 - lanzados[yo], 3 - lanzados[rival],
                           marcador[yo], marcador[rival])
                obj = pols[yo].elegir(x, rng, codicioso, k)        # k: cuál de sus 3 tejos de la mano
                opciones = muestras[yo][OBJETIVOS[obj]]
                caida = opciones[rng.integers(len(opciones))]
                pts, rev = reglas.puntos_tiro(caida, vivas)
                for m in rev:
                    vivas[m] = 0
                marcador[yo] += pts
                mononas[yo] += pts == 9
                lanzados[yo] += 1
                if caida is not None:
                    mejor[yo] = min(mejor[yo], float(np.linalg.norm(caida)))
                if narrar:
                    narrar(mano, yo, OBJETIVOS[obj], caida, pts, dict(marcador))
                if max(marcador.values()) >= meta:
                    break
            if max(marcador.values()) >= meta:
                break
        if max(marcador.values()) < meta:
            g = min(mejor, key=mejor.get)
            if mejor[g] < 9:
                marcador[g] += 1
    return {**marcador, "mononas": mononas}


def punto_de_partida(muestras, reglas, jugador):
    """Arranca apuntándole a lo que mejor le sale (según sus propios tiros de práctica)."""
    W = np.zeros((3, len(OBJETIVOS), 11))
    pts = [np.mean([reglas.puntos_tiro(c, [1, 1, 1, 1])[0] for c in muestras[jugador][o]]) for o in OBJETIVOS]
    W[:, int(np.argmax(pts)), 9] = 2.0          # el rasgo 9 es el "sesgo" (siempre vale 1)
    return W.ravel()


def entrenar(generaciones=25, candidatos=12, partidas=10, semilla=0):
    muestras, reglas = cargar()
    rng = np.random.default_rng(semilla)
    media = {j: punto_de_partida(muestras, reglas, j) for j in JUGADORES}
    desv = {j: np.ones(Politica.TAM) * 0.5 for j in JUGADORES}
    for g in range(generaciones):
        t0 = time.time()
        for yo in JUGADORES:
            rivales = {r: Politica(media[r]) for r in JUGADORES if r != yo}
            cands = media[yo] + desv[yo] * rng.standard_normal((candidatos, Politica.TAM))
            notas = []
            for c in cands:
                pols = {**rivales, yo: Politica(c)}
                dif = 0
                for r in rivales:
                    for _ in range(partidas):
                        m = jugar(yo, r, pols, muestras, reglas, rng, codicioso=True)
                        dif += m[yo] - m[r]
                notas.append(dif)
            el = cands[np.argsort(notas)[-3:]]
            media[yo], desv[yo] = el.mean(0), el.std(0) + 0.03
        print(f"generación {g + 1}/{generaciones} ({time.time() - t0:.0f} s)", flush=True)
    # ¿cuánto mejora cada uno con estrategia? (contra rivales que siempre tiran al bocín)
    mejora = {}
    for yo in JUGADORES:
        base = {j: SiempreBocin() for j in JUGADORES}
        con = {**base, yo: Politica(media[yo])}
        # (codicioso: cada uno juega lo que aprendió, sin probar cosas al azar)
        g0 = g1 = n = 0
        for r in JUGADORES:
            if r == yo:
                continue
            for _ in range(60):
                m0 = jugar(yo, r, base, muestras, reglas, rng)
                m1 = jugar(yo, r, con, muestras, reglas, rng, codicioso=True)
                g0 += m0[yo] > m0[r]
                g1 += m1[yo] > m1[r]
                n += 1
        mejora[yo] = (g0 / n, g1 / n)
        print(f"  {yo:9s} gana {100 * g0 / n:3.0f}% sin estrategia -> {100 * g1 / n:3.0f}% con su estrategia", flush=True)
    json.dump({"estrategias": {j: media[j].tolist() for j in JUGADORES},
               "mejora": mejora}, open("estrategias_torneo.json", "w"), indent=1)
    print("Guardado en estrategias_torneo.json")


def cargar_estrategias():
    e = json.load(open("estrategias_torneo.json"))["estrategias"]
    return {j: Politica(e[j]) for j in JUGADORES}


def tabla_vacia():
    return {j: {"PJ": 0, "PG": 0, "PP": 0, "PF": 0, "PC": 0, "moñonas": 0} for j in JUGADORES}


def anotar(tabla, a, b, m):
    for yo, rival in ((a, b), (b, a)):
        t = tabla[yo]
        t["PJ"] += 1
        t["PF"] += m[yo]
        t["PC"] += m[rival]
        t["moñonas"] += m["mononas"][yo]
        if m[yo] > m[rival]:
            t["PG"] += 1
        else:
            t["PP"] += 1


def ordenar(tabla):
    return sorted(tabla, key=lambda j: (tabla[j]["PG"], tabla[j]["PF"] - tabla[j]["PC"], tabla[j]["PF"]), reverse=True)


def calendario():
    return [(JUGADORES[i], JUGADORES[k]) for i in range(6) for k in range(i + 1, 6)]


def simular_torneo(semilla=None):
    muestras, reglas = cargar()
    pols = cargar_estrategias()
    rng = np.random.default_rng(semilla)
    tabla = tabla_vacia()
    print("\n=== FASE DE GRUPOS (todos contra todos) ===")
    for a, b in calendario():
        m = jugar(a, b, pols, muestras, reglas, rng, codicioso=True)
        anotar(tabla, a, b, m)
        print(f"  {a:9s} {m[a]:2d} - {m[b]:2d} {b}")
    orden = ordenar(tabla)
    print("\n=== TABLA ===")
    print(f"  {'':3s}{'Jugador':10s} PJ PG PP  PF  PC  Dif  Moñonas")
    for i, j in enumerate(orden):
        t = tabla[j]
        print(f"  {i + 1}. {j:10s}{t['PJ']:2d} {t['PG']:2d} {t['PP']:2d} {t['PF']:3d} {t['PC']:3d} {t['PF'] - t['PC']:+4d}  {t['moñonas']}")
    print("\n=== SEMIFINALES ===")
    ganadores, perdedores = [], []
    for a, b in ((orden[0], orden[3]), (orden[1], orden[2])):
        m = jugar(a, b, pols, muestras, reglas, rng, codicioso=True)
        g, p = (a, b) if m[a] > m[b] else (b, a)
        ganadores.append(g)
        perdedores.append(p)
        print(f"  {a:9s} {m[a]:2d} - {m[b]:2d} {b}   -> pasa {g}")
    m = jugar(perdedores[0], perdedores[1], pols, muestras, reglas, rng, codicioso=True)
    tercero = perdedores[0] if m[perdedores[0]] > m[perdedores[1]] else perdedores[1]
    print(f"\n=== TERCER PUESTO ===\n  {perdedores[0]:9s} {m[perdedores[0]]:2d} - {m[perdedores[1]]:2d} {perdedores[1]}")
    m = jugar(ganadores[0], ganadores[1], pols, muestras, reglas, rng, codicioso=True)
    campeon = ganadores[0] if m[ganadores[0]] > m[ganadores[1]] else ganadores[1]
    print(f"\n=== FINAL ===\n  {ganadores[0]:9s} {m[ganadores[0]]:2d} - {m[ganadores[1]]:2d} {ganadores[1]}")
    print(f"\n🏆 CAMPEÓN: {campeon}   (tercer puesto: {tercero})")
    return campeon


if __name__ == "__main__":
    if "--entrenar" in sys.argv:
        entrenar()
    else:
        simular_torneo()
