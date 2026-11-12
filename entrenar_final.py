"""
Entrena a los 6 robots a jugar tejo COMPLETO en la cancha oficial de 18,5 m:
  1. PARARSE desde el piso (empiezan acostados boca abajo)   -> ver levantador.py
  2. AGARRAR el tejo y LANZARLO a la cancha                   -> ver lanzador.py

Cada robot aprende SUS PROPIOS 5 valores de lanzamiento (ver lanzador.py) con el
Método de Entropía Cruzada (CEM), un método de aprendizaje por refuerzo de
"búsqueda de política": en cada ronda prueba 16 lanzamientos distintos, se queda
con los 4 que más puntos dieron, y la siguiente ronda prueba variaciones de esos.
Cada robot empieza con una semilla distinta, así que cada uno termina con su
propio estilo.

    py entrenar_final.py          -> entrena a los 6 (unos minutos) y guarda lanzadores.json
    py ver_final.py               -> los ve jugar en el patio
"""
import json, time
import numpy as np
from mundo_tejo import MundoTejo
from escenario import NOMBRES, DISTANCIA
from mundo_tejo import Z_CABEZA
from lanzador import Lanzador, LIMITES, PARAMETROS, accion_desde_angulos
from levantador import Levantador, LIMITES_TODO, NOMBRES_POSTURA

RONDAS_PARARSE = 30


def levantarse(mundo, parametros):
    """Un intento de pararse desde el piso. Devuelve (nota, ¿quedó de pie?)."""
    mundo._reiniciar(0)
    robot = Levantador(parametros)
    cabeza_max = derecho_max = 0.0
    while not robot.termino:
        mundo.step(robot.accion(mundo, 0)[None])
        cabeza, derecho, _ = mundo._medidas(0)
        cabeza_max = max(cabeza_max, cabeza)
        derecho_max = max(derecho_max, derecho)
    notas = []
    for _ in range(50):                         # ¿se queda de pie y quieto un segundo?
        mundo.step(accion_desde_angulos(mundo, 0, {})[None])
        cabeza, derecho, _ = mundo._medidas(0)
        v = mundo.datos.qvel[mundo.qvel_raiz[0]:mundo.qvel_raiz[0] + 3]
        notas.append(cabeza / Z_CABEZA + derecho - 0.2 * np.linalg.norm(v))
    cabeza, derecho, _ = mundo._medidas(0)
    # premio extra por lo alto que alcanzó a subir la cabeza (para aprender de a poquito)
    return (float(np.mean(notas)) + 0.5 * cabeza_max / Z_CABEZA + 0.5 * derecho_max,
            bool(cabeza > 0.85 * Z_CABEZA and derecho > 0.9))


def aprender_a_pararse(i, mundo):
    rng = np.random.default_rng(2000 + i)
    ancho = LIMITES_TODO[:, 1] - LIMITES_TODO[:, 0]
    media = LIMITES_TODO.mean(1)
    desv = ancho / 3
    alguna_vez_de_pie = False
    mejor, mejor_nota = None, -np.inf
    for ronda in range(RONDAS_PARARSE):
        if ronda == 15 and not alguna_vez_de_pie:
            # No ha dado con la idea: vuelve a empezar probando cosas muy distintas
            media = LIMITES_TODO.mean(1) + rng.normal(0, 0.15, len(ancho)) * ancho
            desv = ancho / 3
            print(f"  [{NOMBRES[i]}] no encuentra cómo pararse; prueba otra estrategia", flush=True)
        candidatos = np.clip(media + desv * rng.standard_normal((POBLACION, len(ancho))),
                             LIMITES_TODO[:, 0], LIMITES_TODO[:, 1])
        resultados = [[levantarse(mundo, c) for _ in range(2)] for c in candidatos]   # 2 intentos c/u
        notas = [np.mean([r[0] for r in rr]) for rr in resultados]
        for c, n, rr in zip(candidatos, notas, resultados):    # recuerda la mejor forma que ha visto
            if all(r[1] for r in rr) and n > mejor_nota:
                mejor_nota, mejor = n, c.copy()
        resultados = [rr[0] for rr in resultados]
        mejores = candidatos[np.argsort(notas)[-MEJORES:]]
        media = mejores.mean(0)
        desv = mejores.std(0) + ancho * 0.01
        de_pie = sum(r[1] for r in resultados)
        alguna_vez_de_pie = alguna_vez_de_pie or de_pie > 0
        print(f"  [{NOMBRES[i]}] pararse, ronda {ronda + 1:2d}: {de_pie}/{POBLACION} intentos terminaron de pie",
              flush=True)
    # Examen final: compara su forma "promedio" con la mejor que encontró y se queda con la que más funcione
    opciones = [media] + ([mejor] if mejor is not None else [])
    examenes = [sum(levantarse(mundo, p)[1] for _ in range(10)) for p in opciones]
    k = int(np.argmax(examenes))
    return opciones[k], examenes[k]

RONDAS, POBLACION, MEJORES, REPETIR = 40, 16, 4, 2
RONDAS_AFINAR = 20


def lanzar(mundo, parametros):
    """Un lanzamiento completo. Devuelve (recompensa, resultado, puntos, distancia al bocín)."""
    jugador = Lanzador(parametros)
    mundo.reset()
    for _ in range(400):
        _, r, _, info = mundo.step(jugador.accion(mundo, 0)[None])
        if "exito" in info[0]:
            return (float(r[0]), info[0].get("resultado"), info[0].get("puntos", 0),
                    info[0].get("distancia", 20.0))
    return -20.0, None, 0, 20.0


def entrenar(i, mundo):
    rng = np.random.default_rng(1000 + i)
    media = rng.uniform(LIMITES[:, 0], LIMITES[:, 1])      # empieza sin saber nada
    desv = (LIMITES[:, 1] - LIMITES[:, 0]) / 3
    historia = []
    for ronda in range(RONDAS):
        candidatos = np.clip(media + desv * rng.standard_normal((POBLACION, len(LIMITES))), LIMITES[:, 0], LIMITES[:, 1])
        notas, greda = [], 0
        for c in candidatos:
            tiros = [lanzar(mundo, c) for _ in range(REPETIR)]
            tiros = [t[:3] for t in tiros]
            notas.append(np.mean([t[0] for t in tiros]))
            greda += sum(t[1] == "greda" for t in tiros)
        mejores = candidatos[np.argsort(notas)[-MEJORES:]]
        media = mejores.mean(0)
        desv = mejores.std(0) + (LIMITES[:, 1] - LIMITES[:, 0]) * 0.005
        historia.append(round(greda / (POBLACION * REPETIR), 3))
        print(f"  [{NOMBRES[i]}] ronda {ronda + 1:2d}: {100 * historia[-1]:3.0f}% de los tiros de práctica en la greda",
              flush=True)
    # Segunda etapa: AFINAR LA PUNTERÍA. Ya cae en la greda; ahora busca acercarse
    # al bocín (embocinadas y moñonas) con cambios pequeñitos y más repeticiones.
    desv = (LIMITES[:, 1] - LIMITES[:, 0]) * 0.03
    for ronda in range(RONDAS_AFINAR):
        candidatos = np.clip(media + desv * rng.standard_normal((POBLACION, len(LIMITES))), LIMITES[:, 0], LIMITES[:, 1])
        notas = []
        for c in candidatos:
            tiros = [lanzar(mundo, c) for _ in range(4)]
            notas.append(np.mean([3 * t[2] - 10 * t[3] + (5 if t[1] == "greda" else 0) for t in tiros]))
        mejores = candidatos[np.argsort(notas)[-MEJORES:]]
        media = mejores.mean(0)
        desv = mejores.std(0) + (LIMITES[:, 1] - LIMITES[:, 0]) * 0.002
        if (ronda + 1) % 5 == 0:
            print(f"  [{NOMBRES[i]}] afinando puntería, ronda {ronda + 1}", flush=True)
    return media, historia


def evaluar(mundo, parametros, n=30):
    res = [lanzar(mundo, parametros) for _ in range(n)]
    pts = [p for _, r, p, _ in res if r == "greda"]
    return {"tiros": n, "greda": len(pts), "mechas": pts.count(3), "embocinadas": pts.count(6),
            "mononas": pts.count(9)}


if __name__ == "__main__":
    import os, sys
    mundo = MundoTejo(1, escenario=False)
    mundo.poner_fase(0, 4, DISTANCIA)
    mundo.examen = True
    salida = {}
    if os.path.exists("lanzadores.json") and len(sys.argv) > 1:
        salida = json.load(open("lanzadores.json", encoding="utf-8"))
    robots = [int(x) for x in sys.argv[1:]] or list(range(6))   # py entrenar_final.py 2 -> solo el Verde
    piso = MundoTejo(1, escenario=False)          # mundo para practicar a pararse
    piso.pararse_libre, piso.acostado_hacia = True, "frente"
    piso.poner_fase(0, 0, dificultad=1.0)
    for i in robots:
        t0 = time.time()
        print(f"\n[{NOMBRES[i]}] 1) aprendiendo a pararse desde el piso...", flush=True)
        params_pararse, examen_pararse = aprender_a_pararse(i, piso)
        print(f"[{NOMBRES[i]}] se para solo en {examen_pararse}/10 intentos ({time.time() - t0:.0f} s)", flush=True)
        t0 = time.time()
        print(f"\n[{NOMBRES[i]}] 2) aprendiendo a agarrar el tejo y lanzar a {DISTANCIA} m...", flush=True)
        params, historia = entrenar(i, mundo)
        examen = evaluar(mundo, params)
        print(f"[{NOMBRES[i]}] listo en {time.time() - t0:.0f} s. Examen final: {examen['greda']}/30 en la greda "
              f"({examen['mechas']} mechas, {examen['embocinadas']} embocinadas, {examen['mononas']} moñonas)",
              flush=True)
        salida[NOMBRES[i]] = {"pararse": [round(float(x), 4) for x in params_pararse],
                              "examen_pararse": f"{examen_pararse}/10",
                              "parametros": [round(float(x), 4) for x in params],
                              "nombres_parametros": PARAMETROS, "historia": historia, "examen": examen}
        with open("lanzadores.json", "w", encoding="utf-8") as f:
            json.dump(salida, f, ensure_ascii=False, indent=1)
    print("\nGuardado en lanzadores.json. Ahora: py ver_final.py")
