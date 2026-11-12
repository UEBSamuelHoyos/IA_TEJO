"""
La ventana para VER a los 6 robotcitos aprendiendo, cada uno con su propio
cerebro y en su propia fase: unos todavía intentando pararse, otros ya lanzando.
Las gráficas están en su propia ventana (graficas.py).

Se abre sola cuando corres entrenar.py, pero también la puedes abrir por
tu cuenta (py ver.py) para ver cómo juega un cerebro ya entrenado.

CONTROLES (con la ventana 3D seleccionada)
  Barra espaciadora : velocidad (normal -> x2 -> x4 -> cámara lenta -> súper lenta)
  Enter             : cambiar de cámara (general, detrás de los jugadores, desde las canchas)
  Borrar (Backspace): volver a la cámara elegida
  Mouse             : clic izquierdo = girar, derecho = mover, rueda = zoom
"""
import os, json, time, threading
from collections import deque
import numpy as np
import torch
import mujoco
import mujoco.viewer
from stable_baselines3 import PPO
from mundo_tejo import MundoTejo, N_MOTORES
from escenario import COLORES, NOMBRES
import letreros

N_JUGADORES = 6
VELOCIDADES = [1.0, 2.0, 4.0, 0.5, 0.2]
CAMARAS = [  # (mira a, distancia, azimut, elevación)
    ([7.0, 0.0, 0.8], 15.0, 35.0, -12.0),     # general
    ([1.5, 0.0, 1.2], 9.0, 20.0, -12.0),      # detrás de los jugadores
    ([4.0, 0.0, 1.4], 17.0, 180.0, -8.0),     # desde las canchas
]


class Ventana:
    def __init__(self):
        self.mundo = MundoTejo(N_JUGADORES, modo_visual=True)
        m = self.mundo
        letreros.pintar_carteles(m.modelo)
        self.id_tv = letreros.pegar_textura(m.modelo, "pantalla_tv", letreros.pantalla_tv([{}] * N_JUGADORES))

        self.visor = mujoco.viewer.launch_passive(
            m.modelo, m.datos, key_callback=self._tecla,
            show_left_ui=False, show_right_ui=False)

        self.i_vel, self.i_cam, self.cuadros = 0, 0, 0
        self._pasos, self._saltados = 0, 0
        self.cerebros = [None] * m.n          # un cerebro por robot
        self.normas = [None] * m.n            # cómo escala cada robot lo que ve
        self.estados = [{} for _ in range(m.n)]
        self.fase_aplicada = [(None, None)] * m.n
        self.marcas = [deque(maxlen=10) for _ in range(m.n)]
        self.estelas = [deque(maxlen=60) for _ in range(m.n)]
        self._anclar()
        m.al_paso_fisica = self._cada_paso
        m.al_caer = lambda i, pos, info: self.marcas[i].append((pos, info["resultado"] == "greda"))

        self.tv_imagen_nueva = None
        self.celebrando_hasta, self.celebrado_por = 0, None

        # Trabajo pesado (cargar cerebro, dibujar el televisor) en un hilo aparte,
        # para que la animación nunca se detenga.
        self.vivo = True
        threading.Thread(target=self._trabajador, daemon=True).start()

    # ---------------- controles ----------------
    def _tecla(self, codigo):
        if codigo == 32:            # ESPACIO
            self.i_vel = (self.i_vel + 1) % len(VELOCIDADES)
            self._anclar()
            print(f"Velocidad: x{VELOCIDADES[self.i_vel]}")
        elif codigo == 257:         # ENTER
            self.i_cam = (self.i_cam + 1) % len(CAMARAS)
            self.cuadros = 50       # la ponemos durante unos cuadros
        elif codigo == 259:         # BORRAR
            self.cuadros = 50

    def _poner_camara(self):
        mira, dist, azim, elev = CAMARAS[self.i_cam]
        with self.visor.lock():
            cam = self.visor.cam
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = mira
            cam.distance, cam.azimuth, cam.elevation = dist, azim, elev

    def _anclar(self):
        self._t0_real, self._t0_sim = time.perf_counter(), self.mundo.datos.time

    # ---------------- hilo de fondo ----------------
    def _trabajador(self):
        fechas, ultimo_tv = [0] * self.mundo.n, None
        while self.vivo:
            for i in range(self.mundo.n):
                try:
                    if os.path.exists(f"estado_{i}.json"):
                        with open(f"estado_{i}.json") as f:
                            self.estados[i] = json.load(f)
                    fecha = os.path.getmtime(f"cerebro_{i}.zip")
                    if fecha != fechas[i] and time.time() - fecha > 0.5:
                        cerebro = PPO.load(f"cerebro_{i}.zip", device="cpu")
                        if os.path.exists(f"normalizador_{i}.npz"):
                            g = np.load(f"normalizador_{i}.npz")
                            self.normas[i] = (g["media"].copy(), np.sqrt(g["var"] + 1e-8))
                        self.cerebros[i] = cerebro
                        fechas[i] = fecha
                except Exception:
                    pass
            celebracion = self.celebrado_por if time.time() < self.celebrando_hasta else None
            clave = (celebracion, tuple((e.get("fase"), e.get("dist"), e.get("mononas"), round(e.get("tasa", 0), 2))
                                        for e in self.estados))
            if clave != ultimo_tv:
                ultimo_tv = clave
                self.tv_imagen_nueva = letreros.pantalla_tv(self.estados, celebracion)
            time.sleep(0.5)

    # ---------------- tiempo real y dibujo ----------------
    def _cada_paso(self):
        vel = VELOCIDADES[self.i_vel]
        # Un cuadro cada 1/60 de segundo de JUEGO; si vamos atrasados, saltamos cuadros.
        self._pasos += 1
        if self._pasos < max(1, round(vel / 60 / self.mundo.modelo.opt.timestep)):
            return
        self._pasos = 0
        objetivo = self._t0_real + (self.mundo.datos.time - self._t0_sim) / vel
        ahora = time.perf_counter()
        if objetivo > ahora:
            time.sleep(objetivo - ahora)
        elif ahora - objetivo > 1.0:
            self._anclar()
        elif ahora - objetivo > 1 / 60 and self._saltados < 4:
            self._saltados += 1
            return
        self._saltados = 0
        self._dibujar()

    def _dibujar(self):
        m = self.mundo
        for i in range(m.n):
            if m.soltado[i] and m.caido[i] is None:
                self.estelas[i].append(m.datos.xpos[m.id_tejo[i]].copy())
            elif not m.soltado[i]:
                self.estelas[i].clear()
        with self.visor.lock():
            esc = self.visor.user_scn
            esc.ngeom = 0

            def bolita(pos, radio, rgba):
                if esc.ngeom < esc.maxgeom:
                    mujoco.mjv_initGeom(esc.geoms[esc.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                        np.array([radio, 0, 0]), np.array(pos, float),
                                        np.eye(3).flatten(), np.array(rgba, np.float32))
                    esc.ngeom += 1

            # La cuerda de ayuda de la fase Pararse
            for i in range(m.n):
                ayuda = m.ayuda(i)
                if ayuda > 0 and esc.ngeom < esc.maxgeom:
                    pecho = m.datos.xipos[m.id_torso[i]].copy()
                    techo = np.array([pecho[0], pecho[1], 3.9])
                    g = esc.geoms[esc.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                                        np.eye(3).flatten(),
                                        np.array([0.55, 0.38, 0.18, 1.0], np.float32))
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.022, pecho, techo)
                    esc.ngeom += 1
            for i in range(m.n):
                c = COLORES[i % len(COLORES)]
                n = len(self.estelas[i])
                for k, p in enumerate(self.estelas[i]):
                    bolita(p, 0.05, (*c, 0.15 + 0.75 * k / max(1, n)))
                for p, en_greda in self.marcas[i]:
                    bolita(p + [0, 0, 0.04], 0.14 if en_greda else 0.09,
                           (*c, 0.95) if en_greda else (*c, 0.45))
            if hasattr(self, "dibujar_extra"):      # efectos extra (p. ej. mechas que estallan)
                self.dibujar_extra(bolita)

        if self.tv_imagen_nueva is not None:
            imagen, self.tv_imagen_nueva = self.tv_imagen_nueva, None
            letreros.pegar_textura(m.modelo, "pantalla_tv", imagen)
            self.visor.update_texture(self.id_tv)
        if self.cuadros < 60:   # el visor reinicia la cámara al abrir: la ponemos en su sitio
            self._poner_camara()
        self.cuadros += 1
        self.visor.sync()

    # ---------------- bucle principal ----------------
    def correr(self):
        m = self.mundo
        obs = m.reset()
        paso = 0
        while self.visor.is_running():
            # ¿Algún robot pasó de fase? Lo ponemos en su nueva fase aquí también
            for i, e in enumerate(self.estados):
                nueva = (e.get("fase"), e.get("dist"), e.get("dificultad"))
                if e and nueva != self.fase_aplicada[i]:
                    self.fase_aplicada[i] = nueva
                    m.poner_fase(i, e["fase"], e["dist"], e.get("dificultad"))
                    m._reiniciar(i)
                    mujoco.mj_forward(m.modelo, m.datos)
                    obs[i] = m._observar(i)
            acciones = np.zeros((m.n, N_MOTORES + 2))
            for i in range(m.n):
                cerebro = self.cerebros[i]
                if cerebro is None:
                    acciones[i] = np.random.uniform(-1, 1, N_MOTORES + 2)
                    continue
                if paso % 8 == 0:
                    try:
                        cerebro.policy.reset_noise(1)
                    except Exception:
                        pass
                o = obs[i:i + 1]
                if self.normas[i] is not None:
                    media, desv = self.normas[i]
                    o = np.clip((o - media) / desv, -10, 10).astype(np.float32)
                try:
                    acciones[i], _ = cerebro.predict(o, deterministic=True)   # lo que sabe, sin el "ruido" de practicar
                except Exception:
                    acciones[i] = 0
            obs, _, _, infos = m.step(acciones)
            paso += 1
            for i, info in enumerate(infos):
                if info.get("puntos") == 9:   # ¡fiesta en el televisor!
                    self.celebrado_por = NOMBRES[i % 8]
                    self.celebrando_hasta = time.time() + 3
        self.vivo = False


if __name__ == "__main__":
    torch.set_num_threads(1)
    if os.name == "nt":   # Windows: prioridad alta para que la ventana vaya fluida
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x8000)
    print(__doc__)
    try:
        Ventana().correr()
    except KeyboardInterrupt:
        pass
