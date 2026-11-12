"""
Cada robot aprende SU PROPIA forma de levantarse (parte B, agentes del cuerpo).

Parte de la forma "como persona" que ya existe (levantarse_humano.json) y cada robot
practica con su propio equipo de agentes (pierna derecha, pierna izquierda, tronco,
brazos) para hacerla a su manera:
    Azul: normal      Rojo: adelanta la IZQUIERDA, rápido, pies abiertos
    Verde: lento, pies juntos      Naranja: adelanta la IZQUIERDA, pies bien abiertos
    Morado: rápido, pies abiertos  Amarillo: adelanta la IZQUIERDA, lento, pies juntos

Para que la cadena de pasos no se desarme, cada paso se practica arrancando desde
VARIOS puntos de partida un poco distintos (las distintas formas en que pudo terminar
el paso anterior) y solo se acepta si funciona desde casi todos.

Es un entrenamiento largo: déjalo corriendo (puede tomar una o dos horas).
    py entrenar_estilos.py            -> los 6 robots
    py entrenar_estilos.py Rojo Verde -> solo esos
Guarda el estilo de cada robot en estilos_levantarse.json; ver_final.py lo usa solo.
"""
import json, os, sys, time
import numpy as np
import mujoco
from mundo_tejo import MundoTejo, Z_CABEZA
from lanzador import accion_desde_angulos

ESTILOS = {"Azul": ("der", 1.0, 0.0), "Rojo": ("izq", 0.85, 4.0), "Verde": ("der", 1.25, -3.0),
           "Naranja": ("izq", 1.1, 6.0), "Morado": ("der", 0.9, 3.0), "Amarillo": ("izq", 1.2, -2.0)}
JUNTAS = {"pierna derecha": ["cadera_y_der", "cadera_x_der", "rodilla_der", "tobillo_der"],
          "pierna izquierda": ["cadera_y_izq", "cadera_x_izq", "rodilla_izq", "tobillo_izq"],
          "tronco": ["abdomen_y", "abdomen_z", "ritmo"],
          "brazos": ["hombro_y", "codo", "hombro_y_izq", "codo_izq"]}
PUNTOS_DE_PARTIDA, RONDAS, RONDAS_SI_FALLA = 5, 10, 18

w = MundoTejo(1, escenario=False)
w.pararse_libre, w.acostado_hacia = True, "frente"
w.poner_fase(0, 0, dificultad=1.0)
B = {n: mujoco.mj_name2id(w.modelo, mujoco.mjtObj.mjOBJ_BODY, n) for n in ["pie_der_0", "pie_izq_0", "pelvis_0"]}
PESO = float(w.modelo.body_subtreemass[B["pelvis_0"]]) * 9.81
_f6 = np.zeros(6)


def foto():
    d = w.datos
    return dict(qpos=d.qpos.copy(), qvel=d.qvel.copy(), ctrl=d.ctrl.copy(), obj=w.objetivo.copy())


def restaurar(f, ruido=0.005):
    d = w.datos
    d.qpos[:], d.qvel[:], d.ctrl[:] = f["qpos"], f["qvel"], f["ctrl"]
    w.objetivo[:] = f["obj"]
    d.qpos[w.qpos_art[0]] += np.random.normal(0, ruido, len(w.qpos_art[0]))
    mujoco.mj_forward(w.modelo, d)


def carga(body):
    d, tot = w.datos, 0.0
    for k in range(d.ncon):
        c = d.contact[k]
        if w.modelo.geom_bodyid[c.geom1] == body or w.modelo.geom_bodyid[c.geom2] == body:
            mujoco.mj_contactForce(w.modelo, d, k, _f6)
            tot += abs(_f6[0])
    return tot / PESO


def planta(body):
    R = w.datos.xmat[body].reshape(3, 3)
    return abs(np.degrees(np.arcsin(np.clip(R[2, 0], -1, 1))))


def espejo(ang):
    """La otra pierna hace lo que hacía la primera (los brazos no son iguales: no se cambian)."""
    out = {}
    for k, v in ang.items():
        pierna = not k.startswith(("hombro", "codo", "muneca"))
        k2 = k[:-4] + "_izq" if (k.endswith("_der") and pierna) else k[:-4] + "_der" if (k.endswith("_izq") and pierna) else k
        out[k2] = -v if (k.startswith("cadera_x") or k == "abdomen_z") else v
    return out


def mover(inicio, seq):
    prev = dict(inicio)
    for ang, dur in seq:
        for t in range(dur):
            x = min(1, (t + 1) / dur)
            x = x * x * (3 - 2 * x)
            a = {c: prev.get(c, 0) + (ang.get(c, 0) - prev.get(c, 0)) * x for c in set(prev) | set(ang)}
            w.step(accion_desde_angulos(w, 0, a)[None])
        prev = ang
    return prev


def medir(etapa, lado, final):
    """¿Quedó bien al terminar este paso? -> (nota, sí/no)"""
    d = w.datos
    c, u, _ = w._medidas(0)
    pd, pi, com = d.xpos[B["pie_der_0"]], d.xpos[B["pie_izq_0"]], d.subtree_com[B["pelvis_0"]]
    if etapa == "cuatro apoyos":
        e = d.xmat[w.id_torso[0]].reshape(3, 3)[:, 2]
        return -abs(c - 0.72) + e[0], abs(c - 0.72) < 0.1 and e[0] > 0.8
    if etapa == "posición de salida":
        adel = (pd if lado == "der" else pi)[0] - com[0]
        return -abs(c - 0.72) + adel, abs(c - 0.72) < 0.12 and adel > -0.2
    if etapa == "cuclillas (pies juntos)":
        j, an = abs(pd[0] - pi[0]), abs(pd[1] - pi[1])
        return -j - 0.5 * abs(an - 0.28) + c, j < 0.12 and an > 0.15 and c > 0.55
    if etapa == "peso en los pies":
        cg = carga(B["pie_der_0"]) + carga(B["pie_izq_0"])
        dx = abs(com[0] - (pd[0] + pi[0]) / 2)
        pl = (planta(B["pie_der_0"]) + planta(B["pie_izq_0"])) / 2
        return 2 * min(cg, 1) - 3 * dx - pl / 60, bool(cg > 0.7 and dx < 0.1 and pl < 20 and c > 0.45)
    arriba = 0
    for _ in range(150):
        w.step(accion_desde_angulos(w, 0, final)[None])
        arriba += w._medidas(0)[0] > 0.85 * Z_CABEZA
    return arriba / 150 + w._medidas(0)[1], bool(arriba >= 142 and w._medidas(0)[1] > 0.9)


class Agente:
    """Una parte del cuerpo: aprende cuánto cambiar sus articulaciones en cada postura."""
    def __init__(self, nombre, K, rng, ritmo):
        self.nombre, self.j, self.K, self.rng = nombre, JUNTAS[nombre], K, rng
        lim, med = [], []
        for _ in range(K):
            for c in self.j:
                lim.append((0.7, 1.5) if c == "ritmo" else (-15, 15))
                med.append(ritmo if c == "ritmo" else 0.0)
        self.lim, self.media = np.array(lim, float), np.array(med, float)
        self.desv = (self.lim[:, 1] - self.lim[:, 0]) / 8

    def probar(self, n):
        return np.clip(self.media + self.desv * self.rng.standard_normal((n, len(self.media))), self.lim[:, 0], self.lim[:, 1])

    def aprender(self, cands, notas):
        el = cands[np.argsort(notas)[-2:]]
        self.media, self.desv = el.mean(0), el.std(0) + (self.lim[:, 1] - self.lim[:, 0]) * 0.01


def aplicar(base, agentes, valores):
    seq = []
    for k, (ang, dur) in enumerate(base):
        a, escala = dict(ang), 1.0
        for ag in agentes:
            for c, x in zip(ag.j, valores[ag.nombre].reshape(ag.K, len(ag.j))[k]):
                if c == "ritmo":
                    escala = x
                else:
                    a[c] = a.get(c, 0.0) + x
        seq.append((a, max(5, int(dur * escala))))
    return seq


def entrenar(nombre, camino, intento=0):
    lado, ritmo, abre = ESTILOS[nombre]
    rng = np.random.default_rng(300 + 17 * intento + list(ESTILOS).index(nombre))
    inicios = []
    for _ in range(PUNTOS_DE_PARTIDA):
        w._reiniciar(0)
        inicios.append(foto())
    pose, pasos = {}, []
    for etapa, seq in camino:
        base = [(espejo(a) if lado == "izq" else dict(a), d) for a, d in seq]
        if etapa in ("cuclillas (pies juntos)", "peso en los pies", "de pie"):
            base = [({**a, "cadera_x_der": a.get("cadera_x_der", 0) - abre,
                      "cadera_x_izq": a.get("cadera_x_izq", 0) + abre}, d) for a, d in base]
        final = base[-1][0]
        ags = [Agente(n, len(base), rng, ritmo) for n in JUNTAS]

        def evaluar(valores, estados):
            s, r = aplicar(base, ags, valores), []
            for f in estados:
                restaurar(f)
                mover(pose, s)
                r.append(medir(etapa, lado, final))
            return float(np.mean([x[0] for x in r])) + 2 * np.mean([x[1] for x in r]), sum(x[1] for x in r)

        cero = {a.nombre: a.media.copy() for a in ags}
        n0, e0 = evaluar(cero, inicios)
        meta = len(inicios) - 1                     # tiene que funcionar desde casi todos los puntos de partida
        mejor = (n0, cero) if e0 >= meta else (-1e9, None)
        if mejor[1] is None:
            for a in ags:
                a.desv = (a.lim[:, 1] - a.lim[:, 0]) / 4
        for _ in range(RONDAS if mejor[1] is not None else RONDAS_SI_FALLA):
            sub = [inicios[i] for i in rng.choice(len(inicios), 3, replace=False)]
            for ag in ags:
                cands, notas = ag.probar(4), []
                for c in cands:
                    val = {b.nombre: (c if b is ag else b.media) for b in ags}
                    n, e = evaluar(val, sub)
                    notas.append(n)
                    if e >= 3:
                        n2, e2 = evaluar(val, inicios)
                        if e2 >= meta and n2 > mejor[0]:
                            mejor = (n2, {k: v.copy() for k, v in val.items()})
                ag.aprender(cands, notas)
        if mejor[1] is None:
            print(f"  [{nombre}] no encontró cómo hacer '{etapa}' a su manera; se queda con la forma original")
            return None
        s = aplicar(base, ags, mejor[1])
        nuevos = []
        for f in inicios:
            restaurar(f)
            fin = mover(pose, s)
            if medir(etapa, lado, final)[1]:
                nuevos.append(foto())
        print(f"  [{nombre}] {etapa}: funciona desde {len(nuevos)}/{len(inicios)} puntos de partida", flush=True)
        pose = fin
        pasos += [{"etapa": etapa, "angulos": {k: round(float(x), 2) for k, x in a.items()}, "duracion": int(d)}
                  for a, d in s]
        if etapa != "de pie":
            if len(nuevos) < 2:
                print(f"  [{nombre}] se le desarmó la cadena en '{etapa}'")
                return None
            while len(nuevos) < PUNTOS_DE_PARTIDA:
                nuevos.append(nuevos[len(nuevos) % 2])
            inicios = nuevos
    return pasos


def examen(pasos, n=10):
    ok = 0
    for _ in range(n):
        w._reiniciar(0)
        prev = mover({}, [(p["angulos"], p["duracion"]) for p in pasos])
        arriba = 0
        for _ in range(150):
            w.step(accion_desde_angulos(w, 0, prev)[None])
            arriba += w._medidas(0)[0] > 0.85 * Z_CABEZA
        ok += arriba >= 142
    return ok


if __name__ == "__main__":
    base = json.load(open("levantarse_humano.json", encoding="utf-8"))["pasos"]
    camino = []
    for p in base:
        if not camino or camino[-1][0] != p["etapa"]:
            camino.append((p["etapa"], []))
        camino[-1][1].append((p["angulos"], p["duracion"]))
    salida = json.load(open("estilos_levantarse.json", encoding="utf-8")) if os.path.exists("estilos_levantarse.json") else {}
    for nombre in (sys.argv[1:] or list(ESTILOS)):
        t0 = time.time()
        print(f"\n[{nombre}] aprendiendo su propia forma de levantarse...", flush=True)
        for intento in range(3):
            pasos = entrenar(nombre, camino, intento)
            if pasos:
                nota = examen(pasos)
                print(f"[{nombre}] jugada completa desde el piso: {nota}/10 ({time.time() - t0:.0f} s)", flush=True)
                if nota >= 5:
                    salida[nombre] = {"estilo": ESTILOS[nombre], "examen": f"{nota}/10", "pasos": pasos}
                    json.dump(salida, open("estilos_levantarse.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                    break
            print(f"[{nombre}] vuelve a intentarlo con otras variaciones...", flush=True)
    print("\nListo. Los estilos que funcionaron están en estilos_levantarse.json")
