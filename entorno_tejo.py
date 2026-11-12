"""
Paso 2: el entorno de aprendizaje.

Un "entorno" es el mundo visto desde los ojos de la IA. Responde tres preguntas:
  1. ¿Qué VE el agente?       -> la observación
  2. ¿Qué PUEDE HACER?        -> las acciones
  3. ¿Qué tan bien lo hizo?   -> la recompensa

Usamos el formato de la librería Gymnasium, que es el que entienden
los algoritmos de aprendizaje por refuerzo (como PPO).
"""
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces


class TejoEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, ruta_xml="tejo_humanoide.xml", render_mode=None):
        self.modelo = mujoco.MjModel.from_xml_path(ruta_xml)
        self.datos = mujoco.MjData(self.modelo)
        self.render_mode = render_mode
        self._renderizador = None
        # Función opcional que se llama en cada paso de física.
        # La usamos para dibujar la simulación en vivo en una ventana.
        self.al_paso_fisica = None

        # El agente decide cada 0,02 s (50 veces por segundo).
        # Cada decisión equivale a 10 pasos de física de 0,002 s.
        self.pasos_fisica_por_accion = 10
        self.max_decisiones = 75  # 1,5 segundos para hacer el lanzamiento

        # Atajos a las partes del modelo que vamos a consultar
        m = self.modelo
        self.id_agarre = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "agarre")
        self.id_tejo = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "tejo")
        self.geom_tejo = m.body(self.id_tejo).geomadr[0]
        self.geom_greda = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "greda")
        self.geom_piso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "piso")
        self.id_bocin = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "bocin_centro")
        self.id_palma = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "palma")
        self.ids_mechas = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"mecha_{i}") for i in range(1, 5)]

        # Las articulaciones del cuerpo (todas menos la del tejo, que es la 0)
        nombres = ["abdomen_z", "abdomen_y", "hombro_y", "hombro_x", "hombro_z", "codo", "muneca"]
        self.qpos_cuerpo = [m.joint(n).qposadr[0] for n in nombres]
        self.qvel_cuerpo = [m.joint(n).dofadr[0] for n in nombres]

        # ---------- 2. LAS ACCIONES ----------
        # 7 números para los motores (entre -1 y 1) + 1 número para "soltar".
        # Si el octavo número es mayor que 0, el agente suelta el tejo.
        self.action_space = spaces.Box(-1.0, 1.0, shape=(8,), dtype=np.float32)

        # ---------- 1. LA OBSERVACIÓN ----------
        # 7 ángulos + 7 velocidades de las articulaciones
        # + posición (3) y velocidad (3) de la mano + tiempo transcurrido (1) = 21
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(21,), dtype=np.float32)

    # ------------------------------------------------------------------
    def _observar(self):
        d = self.datos
        angulos = d.qpos[self.qpos_cuerpo]
        velocidades = d.qvel[self.qvel_cuerpo] / 10.0  # escaladas para que no sean tan grandes
        pos_mano = d.site_xpos[self.id_palma]
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.modelo, d, mujoco.mjtObj.mjOBJ_SITE, self.id_palma, vel, 0)
        vel_mano = vel[3:] / 10.0
        tiempo = [self.decision / self.max_decisiones]
        return np.concatenate([angulos, velocidades, pos_mano, vel_mano, tiempo]).astype(np.float32)

    def _toca(self, geom):
        for c in self.datos.contact[: self.datos.ncon]:
            if (c.geom1 == self.geom_tejo and c.geom2 == geom) or (c.geom2 == self.geom_tejo and c.geom1 == geom):
                return True
        return False

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.modelo, self.datos)
        self.datos.eq_active[self.id_agarre] = 1  # el tejo empieza en la mano
        mujoco.mj_forward(self.modelo, self.datos)
        self.decision = 0
        self.soltado = False
        return self._observar(), {}

    def step(self, accion):
        accion = np.clip(accion, -1, 1)
        self.datos.ctrl[:] = accion[:7]

        # ¿Decidió soltar el tejo?
        if not self.soltado and accion[7] > 0:
            self.datos.eq_active[self.id_agarre] = 0
            self.soltado = True

        for _ in range(self.pasos_fisica_por_accion):
            mujoco.mj_step(self.modelo, self.datos)
            if self.al_paso_fisica:
                self.al_paso_fisica()
        self.decision += 1

        if self.soltado:
            # Ya soltó: el cuerpo no puede hacer nada más, así que
            # adelantamos la física hasta que el tejo caiga.
            return self._terminar_vuelo()

        if self.decision >= self.max_decisiones:
            # Se le acabó el tiempo y nunca soltó el tejo: castigo.
            return self._observar(), -25.0, True, False, {"resultado": "no soltó"}

        # Mientras tiene el tejo en la mano, no recibe recompensa.
        return self._observar(), 0.0, False, False, {}

    # ------------------------------------------------------------------
    def _terminar_vuelo(self):
        """Simula el vuelo del tejo hasta que toque la greda o el piso."""
        self.datos.ctrl[:] = 0
        resultado = "no cayó"
        for _ in range(3000):  # máximo 6 segundos de vuelo
            mujoco.mj_step(self.modelo, self.datos)
            if self.al_paso_fisica:
                self.al_paso_fisica()
            if self._toca(self.geom_greda):
                resultado = "greda"
                break
            if self._toca(self.geom_piso):
                resultado = "piso"
                break

        pos_tejo = self.datos.xpos[self.id_tejo].copy()
        distancia = float(np.linalg.norm(pos_tejo - self.datos.site_xpos[self.id_bocin]))
        puntos = self._puntaje(resultado, pos_tejo, distancia)

        # ---------- 3. LA RECOMPENSA ----------
        # Base: entre más cerca del bocín, mejor (menos castigo).
        recompensa = -min(distancia, 20.0)
        # Premios extra por los puntos del tejo de verdad
        if resultado == "greda":
            recompensa += 2.0
        recompensa += 3.0 * puntos

        info = {"resultado": resultado, "distancia": distancia, "puntos": puntos,
                "caida": pos_tejo}
        return self._observar(), recompensa, True, False, info

    def _puntaje(self, resultado, pos_tejo, distancia):
        """Reglas del tejo: mecha = 3, embocinada = 6, moñona = 9."""
        if resultado != "greda":
            return 0
        embocinada = distancia < 0.08
        mecha = any(
            np.linalg.norm(pos_tejo - self.datos.geom_xpos[g]) < 0.065 for g in self.ids_mechas
        )
        if embocinada and mecha:
            return 9
        if embocinada:
            return 6
        if mecha:
            return 3
        return 0

    # ------------------------------------------------------------------
    def render(self):
        if self._renderizador is None:
            self._renderizador = mujoco.Renderer(self.modelo, 360, 540)
        self._renderizador.update_scene(self.datos, camera="lateral")
        return self._renderizador.render()
