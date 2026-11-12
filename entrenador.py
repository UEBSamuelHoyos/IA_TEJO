"""
Entrena a UN robotcito, con su propio cerebro. (entrenar.py abre uno por robot.)

    py entrenador.py 0      -> entrena al robot Azul
    py entrenador.py 3      -> entrena al robot Naranja

Cada robot practica en 4 copias invisibles de sí mismo y avanza de fase
por su cuenta cuando ya domina la fase en la que está:

    PARARSE (desde acostado, con una cuerda que lo ayuda y que se va soltando)
       -> EQUILIBRIO -> AGARRAR -> LANZAR (cancha de 4 m a 18,5 m) -> MOÑONA
"""
import os, sys, json, time
from collections import deque
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize
from mundo_tejo import MundoTejo, FASES, DIST_INICIAL
from escenario import COLORES, NOMBRES, DISTANCIA

VERSION = 10
COPIAS = 4                       # copias invisibles con las que practica cada robot
PASO_CANCHA = 0.5                # cuánto se aleja la cancha cada vez que mejora (pasitos cortos)
PASO_DIFICULTAD = 0.1            # cuánto menos ayuda la cuerda cada vez que mejora
# Qué tan bien tiene que hacerlo (en los últimos 100 intentos) para pasar de fase
META = {0: 0.6, 1: 0.8, 2: 0.7, 3: 0.4}


def reemplazar_seguro(temporal, final):
    for _ in range(40):
        try:
            os.replace(temporal, final)
            return
        except PermissionError:
            time.sleep(0.05)


class Maestro(BaseCallback):
    """Lleva la cuenta de cómo le va al robot y decide cuándo pasa de fase."""

    def __init__(self, mundo, i, estado):
        super().__init__()
        self.mundo, self.i = mundo, i
        self.e = estado
        self.exitos = deque(maxlen=100)
        self.inicio = time.time() - self.e.get("segundos", 0)
        self.mundo_examen = None
        self.rondas = 0
        self.aplicar_fase()

    def examen(self, n_tiros=24):
        """Examen de lanzamiento: el robot tira SIN el ruido de práctica (lo que de verdad
        sabe), siempre a su cancha más lejana. Mientras practica, sus movimientos llevan
        temblores a propósito para descubrir cosas nuevas; esos temblores le hacen fallar
        tiros que en realidad ya sabe hacer, así que no sirven para decidir si avanza."""
        if self.mundo_examen is None:
            self.mundo_examen = MundoTejo(4, escenario=False)
            self.mundo_examen.examen = True
        m, e = self.mundo_examen, self.e
        for k in range(m.n):
            m.poner_fase(k, e["fase"], e["dist"], e["dificultad"])
        normalizar = self.model.get_env().normalize_obs
        obs = m.reset()
        aciertos, tiros = 0, 0
        for _ in range(4000):
            acciones, _ = self.model.predict(normalizar(obs), deterministic=True)
            obs, _, _, infos = m.step(acciones)
            for info in infos:
                if "exito" in info:
                    tiros += 1
                    aciertos += bool(info["exito"])
            if tiros >= n_tiros:
                break
        return aciertos / max(tiros, 1)

    def aplicar_fase(self):
        for k in range(self.mundo.n):
            self.mundo.poner_fase(k, self.e["fase"], self.e["dist"], self.e["dificultad"])
        self.exitos.clear()
        self.intentos_nivel = 0          # cuántos intentos lleva en el nivel actual

    def _on_step(self):
        e = self.e
        for info in self.locals["infos"]:
            if info.get("resultado") in ("greda", "piso"):          # un lanzamiento
                e["lanzamientos"] += 1
                if info["puntos"] == 9 and e["fase"] == 4:   # solo cuentan a 18,5 m
                    e["mononas"] += 1
                    if e.get("primera_monona") is None:
                        e["primera_monona"] = e["lanzamientos"]
                if info["resultado"] == "greda":
                    e["greda"] += 1
                e["ultima_distancia"] = round(info["distancia"], 2)
            # En LANZAR, el éxito que cuenta para avanzar es el de la cancha más lejana
            en_frontera = info.get("dist_cancha", e["dist"]) >= e["dist"] - 0.01
            if "exito" in info and info.get("fase", e["fase"]) == e["fase"] and en_frontera:
                self.exitos.append(1.0 if info["exito"] else 0.0)
                e["intentos"] += 1
                self.intentos_nivel += 1
        return True

    def _on_rollout_end(self):
        e = self.e
        e["generacion"] += 1
        e["segundos"] = time.time() - self.inicio
        tasa = float(np.mean(self.exitos)) if self.exitos else 0.0
        e["tasa"] = round(tasa, 3)

        # En LANZAR se decide con un examen sin ruido cada 6 generaciones
        domina = e["fase"] < 4 and len(self.exitos) >= 60 and tasa >= META[e["fase"]]
        no_puede = self.intentos_nivel >= 1500 and len(self.exitos) >= 80 and tasa < 0.05
        if e["fase"] == 3:
            self.rondas += 1
            domina = no_puede = False
            if self.rondas % 6 == 0:
                nota = self.examen()
                e["examen"] = round(nota, 3)
                print(f"[{NOMBRES[self.i]}] Examen a {e['dist']:.1f} m (sin temblores): "
                      f"{100 * nota:.0f}% en la greda", flush=True)
                domina = nota >= 0.5
                no_puede = self.intentos_nivel >= 3000 and nota < 0.05

        # ¿Ya domina esta fase?
        if domina:
            if e["fase"] == 0 and e["dificultad"] < 1.0:
                e["dificultad"] = round(min(1.0, e["dificultad"] + PASO_DIFICULTAD), 2)
                print(f"[{NOMBRES[self.i]}] ¡Ya se para! La cuerda ahora le ayuda menos "
                      f"({100 * (1 - e['dificultad']):.0f}% de ayuda)", flush=True)
            elif e["fase"] == 3 and e["dist"] < DISTANCIA:
                e["dist"] = min(DISTANCIA, e["dist"] + PASO_CANCHA)
                print(f"[{NOMBRES[self.i]}] ¡Mejoró! La cancha se aleja a {e['dist']:.1f} m", flush=True)
            else:
                e["fase"] += 1
                if e["fase"] == 3:
                    e["dist"] = DIST_INICIAL
                e["cambios"].append([e["intentos"], e["fase"], round(e["segundos"] / 60, 1)])
                print(f"[{NOMBRES[self.i]}] ¡Pasó a la fase {FASES[e['fase']]}! "
                      f"({e['segundos'] / 60:.1f} min)", flush=True)
            self.aplicar_fase()

        # ¿Le está yendo muy mal? Entonces le facilitamos un poco las cosas
        # (la cuerda vuelve a ayudar más, o la cancha se acerca). Así nunca se queda atascado.
        # (le damos mucha paciencia: al menos 1500 intentos en el nivel nuevo antes de rendirse)
        elif no_puede:
            if e["fase"] == 0 and e["dificultad"] > 0:
                e["dificultad"] = round(max(0.0, e["dificultad"] - PASO_DIFICULTAD), 2)
                print(f"[{NOMBRES[self.i]}] Le está costando: la cuerda le vuelve a ayudar más "
                      f"({100 * (1 - e['dificultad']):.0f}% de ayuda)", flush=True)
                self.aplicar_fase()
            elif e["fase"] == 3 and e["dist"] > DIST_INICIAL:
                e["dist"] = max(DIST_INICIAL, e["dist"] - PASO_CANCHA)
                print(f"[{NOMBRES[self.i]}] Le está costando: la cancha se acerca a {e['dist']:.1f} m",
                      flush=True)
                self.aplicar_fase()

        e["historia"].append([e["intentos"], e["fase"], round(e["dist"], 1), round(tasa, 3),
                              round(e["segundos"] / 60, 2), e["dificultad"]])
        if len(e["historia"]) > 3000:
            e["historia"] = e["historia"][::2]

        if e["generacion"] % 3 == 0:
            n = NOMBRES[self.i]
            self.model.save(f"cerebro_{self.i}_tmp.zip")
            reemplazar_seguro(f"cerebro_{self.i}_tmp.zip", f"cerebro_{self.i}.zip")
            guardar_normalizador(self.model.get_env(), self.i)
            with open(f"estado_{self.i}_tmp.json", "w") as f:
                json.dump(e, f)
            reemplazar_seguro(f"estado_{self.i}_tmp.json", f"estado_{self.i}.json")
            extra = f" | cuerda {100 * (1 - e['dificultad']):.0f}%" if e["fase"] == 0 else ""
            if e["fase"] == 3 and "examen" in e:
                extra += f" | último examen {100 * e['examen']:.0f}%"
            extra += f" | cancha {e['dist']:.1f} m" if e["fase"] == 3 else ""
            extra += f" | moñonas {e['mononas']}" if e["fase"] == 4 else ""
            print(f"[{n:8s}] fase {FASES[e['fase']]:10s} | éxito {100 * tasa:5.1f}%{extra} | "
                  f"{e['segundos'] / 60:.1f} min", flush=True)


def guardar_normalizador(venv, i):
    """Guarda cómo 'escalar' lo que ve el robot (la ventana 3D lo necesita)."""
    np.savez(f"normalizador_{i}_tmp.npz", media=venv.obs_rms.mean, var=venv.obs_rms.var)
    reemplazar_seguro(f"normalizador_{i}_tmp.npz", f"normalizador_{i}.npz")


def estado_nuevo():
    return {"version": VERSION, "fase": 2, "dist": DIST_INICIAL, "generacion": 0, "intentos": 0,
            "lanzamientos": 0, "greda": 0, "mononas": 0, "primera_monona": None, "tasa": 0.0,
            "segundos": 0, "historia": [], "cambios": [], "ultima_distancia": None, "dificultad": 0.1}


if __name__ == "__main__":
    i = int(sys.argv[1])
    torch.set_num_threads(1)
    if os.name == "nt":   # prioridad baja para no trabar la ventana
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)

    mundo = MundoTejo(COPIAS, colores=[COLORES[i % len(COLORES)]] * COPIAS, semilla=i, escenario=False)
    # Normalizar lo que ve el robot (todas las medidas en una escala parecida): ayuda muchísimo
    entorno = VecNormalize(mundo, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
    estado, cerebro = None, None
    if os.path.exists(f"estado_{i}.json") and os.path.exists(f"cerebro_{i}.zip"):
        try:
            estado = json.load(open(f"estado_{i}.json"))
            if estado.get("version") != VERSION:
                raise ValueError
            cerebro = PPO.load(f"cerebro_{i}.zip", env=entorno, device="cpu")
            if os.path.exists(f"normalizador_{i}.npz"):
                guardado = np.load(f"normalizador_{i}.npz")
                entorno.obs_rms.mean, entorno.obs_rms.var = guardado["media"], guardado["var"]
                entorno.obs_rms.count = 1e5
            print(f"[{NOMBRES[i]}] sigue desde la fase {FASES[estado['fase']]}", flush=True)
        except Exception:
            estado, cerebro = None, None
    if cerebro is None:
        estado = estado_nuevo()
        cerebro = PPO("MlpPolicy", entorno, n_steps=512, batch_size=512, n_epochs=10, gamma=0.99,
                      learning_rate=3e-4, use_sde=True, sde_sample_freq=8,
                      policy_kwargs=dict(log_std_init=-1.0, ortho_init=False,
                                         net_arch=dict(pi=[256, 256], vf=[256, 256])),
                      device="cpu", verbose=0, seed=i)
        print(f"[{NOMBRES[i]}] empieza desde cero: de pie, junto a la mesita del tejo", flush=True)
    try:
        cerebro.learn(total_timesteps=200_000_000, callback=Maestro(mundo, i, estado),
                      reset_num_timesteps=False)
    except KeyboardInterrupt:
        pass
    cerebro.save(f"cerebro_{i}.zip")
    guardar_normalizador(entorno, i)
    with open(f"estado_{i}.json", "w") as f:
        json.dump(estado, f)
