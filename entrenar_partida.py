"""
Entrena la ESTRATEGIA de los dos equipos jugando partidas entre ellos (multiagente).

Método: autojuego (self-play) con el Método de Entropía Cruzada. Por turnos, cada
equipo prueba variaciones de su estrategia contra la estrategia ACTUAL del rival y
se queda con las que más partidas ganan. Como el rival también va mejorando, cada
equipo tiene que adaptarse a lo que hace el otro.

Los tiros usan la física real: muestras_tiros.json guarda dónde cayeron 30
lanzamientos reales de cada robot a cada objetivo (con el temblor natural del pulso).

    py entrenar_partida.py
"""
import json, time
import numpy as np
from partida import Politica, SiempreBocin, Reglas, jugar, tasa_victorias, OBJETIVOS, N_RASGOS, EQUIPOS

GENERACIONES, CANDIDATOS, PARTIDAS = 60, 20, 60


def cargar():
    datos = json.load(open("muestras_tiros.json"))
    muestras = {j: {o: [None if c is None else np.array(c) for c in cs] for o, cs in objs.items()}
                for j, objs in datos["muestras"].items()}
    reglas = Reglas([datos["mechas"][f"mecha {k}"] for k in range(1, 5)])
    return muestras, reglas


def mejorar(equipo, media, desv, rival, muestras, reglas, rng):
    """Una ronda de práctica de un equipo contra la estrategia actual del rival."""
    cands = media + desv * rng.standard_normal((CANDIDATOS, len(media)))
    notas = []
    for c in cands:
        pol = Politica(c)
        pols = {equipo: pol, [e for e in EQUIPOS if e != equipo][0]: rival}
        gana = 0
        for _ in range(PARTIDAS):
            m = jugar(pols, muestras, reglas, rng)
            otro = [e for e in EQUIPOS if e != equipo][0]
            gana += m[equipo] - m[otro]               # diferencia de puntos: señal más fina que solo ganar/perder
        notas.append(gana / PARTIDAS)
    mejores = cands[np.argsort(notas)[-4:]]
    return mejores.mean(0), mejores.std(0) + 0.03, max(notas)


if __name__ == "__main__":
    muestras, reglas = cargar()
    rng = np.random.default_rng(0)
    D = Politica.TAM
    est = {e: [np.zeros(D), np.ones(D) * 1.0] for e in EQUIPOS}
    base = SiempreBocin()
    historia = []
    referencia = tasa_victorias(base, base, muestras, reglas, rng, 1000)
    print(f"Sin estrategia (los dos equipos siempre al bocín): AZUL gana el {100 * referencia:.0f}% "
          f"(los del equipo AMARILLO tienen mejor puntería)", flush=True)
    for g in range(GENERACIONES):
        t0 = time.time()
        for e in EQUIPOS:
            rival = Politica(est[[x for x in EQUIPOS if x != e][0]][0])
            est[e][0], est[e][1], _ = mejorar(e, est[e][0], est[e][1], rival, muestras, reglas, rng)
        pa, pb = Politica(est["AZUL"][0]), Politica(est["AMARILLO"][0])
        if (g + 1) % 5:
            continue
        r = {"generacion": g + 1,
             "AZUL_vs_novato": tasa_victorias(pa, base, muestras, reglas, rng, 400),
             "novato_vs_AMARILLO": tasa_victorias(base, pb, muestras, reglas, rng, 400),
             "AZUL_vs_AMARILLO": tasa_victorias(pa, pb, muestras, reglas, rng, 400)}
        historia.append(r)
        print(f"generación {g + 1:2d}: AZUL con estrategia vs AMARILLO novato: AZUL gana {100 * r['AZUL_vs_novato']:.0f}% | "
              f"AZUL novato vs AMARILLO con estrategia: AZUL gana {100 * r['novato_vs_AMARILLO']:.0f}% | "
              f"los dos con estrategia: AZUL gana {100 * r['AZUL_vs_AMARILLO']:.0f}%", flush=True)
    json.dump({"AZUL": est["AZUL"][0].tolist(), "AMARILLO": est["AMARILLO"][0].tolist(),
               "historia": historia, "referencia_sin_estrategia": referencia, "objetivos": OBJETIVOS}, open("estrategias.json", "w"), indent=1)
    print("Guardado en estrategias.json")
