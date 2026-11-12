"""
El mundo del tejo, versión "desde cero".

Cada robotcito es LIBRE: no está anclado a nada. Tiene piernas, tronco,
dos brazos y una mano que puede abrir y cerrar. Tiene que aprender, en orden:

    (En esta versión los robots YA saben estar de pie: su pelvis está fija y
     empiezan directamente en la fase AGARRAR.)

    Fase 0  PARARSE      empieza acostado en el piso y tiene que ponerse de pie.
                         Al principio una "cuerda" lo ayuda a levantarse; a medida
                         que mejora, la cuerda ayuda cada vez menos.
    Fase 1  EQUILIBRIO   mantenerse de pie sin caerse
    Fase 2  AGARRAR      tomar el tejo de la mesita sin caerse
    Fase 3  LANZAR       lanzarlo a la cancha; la cancha empieza cerca y se aleja
    Fase 4  MOÑONA       cancha a 18,5 m: buscar la moñona

Cada carril tiene su propia fase y su propia distancia de cancha, así que
cada robot puede ir a su propio ritmo.
"""
import re
import numpy as np
import mujoco
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv
from escenario import CARRIL, DISTANCIA, COLORES, NOMBRES, ASSETS, _rgba, _escenario

FASES = ["PARARSE", "EQUILIBRIO", "AGARRAR", "LANZAR", "MOÑONA"]
DIST_INICIAL = 4.0            # la cancha empieza a 4 m en la fase LANZAR

# (nombre, kp, fuerza máxima) de cada motor. Son "servos": el cerebro elige
# el ángulo al que quiere llevar cada articulación y el motor hace la fuerza.
MOTORES = [
    ("abdomen_z", 50, 35), ("abdomen_y", 40, 25),
    ("cadera_y_der", 45, 30), ("cadera_x_der", 30, 20), ("rodilla_der", 45, 30), ("tobillo_der", 25, 15),
    ("cadera_y_izq", 45, 30), ("cadera_x_izq", 30, 20), ("rodilla_izq", 45, 30), ("tobillo_izq", 25, 15),
    ("hombro_y", 15, 9), ("hombro_x", 180, 120), ("hombro_z", 90, 60), ("codo", 50, 30), ("muneca", 6, 4),
    ("hombro_y_izq", 40, 25), ("codo_izq", 25, 15),
]
N_MOTORES = len(MOTORES)
UMBRAL_SOLTAR = 0.3
PIERNAS = [k for k, (nom, _, _) in enumerate(MOTORES) if nom.split("_")[0] in ("cadera", "rodilla", "tobillo")]
# Tamaño de los robots. Con 1 miden unos 80 cm; con 2 miden como una persona (~1,6 m).
# Tiene que ser grande: con un brazo corto, el brazo debe moverse tan rápido para llegar
# a 18,5 m que soltar el tejo 2 milésimas antes o después lo manda 7 m más lejos.
ESCALA = 2.0
# Medidas del diseño original (robot de 80 cm); abajo se agrandan según ESCALA
_Z_PELVIS, _Z_TEJO_MESA, _MESA = 0.387, 0.40, (0.0, -0.35)
Z_PELVIS = _Z_PELVIS * ESCALA          # altura de la pelvis cuando está de pie
Z_CABEZA = 0.785 * ESCALA              # altura de la cabeza cuando está de pie
Z_TORSO = 0.64 * ESCALA                # altura del centro del pecho cuando está de pie
MESA = (_MESA[0] * ESCALA, _MESA[1] * ESCALA)   # mesita a la derecha del robot
Z_TEJO_MESA = _Z_TEJO_MESA * ESCALA
ALCANCE_AGARRE = 0.08 * ESCALA
# Un cuerpo el doble de grande pesa 8 veces más y sus brazos son el doble de largos:
# los motores necesitan unas 16 veces más fuerza para moverse igual.
FUERZA_MOTORES = ESCALA ** 4         # qué tan cerca debe estar la palma para agarrar


def _escalar(xml, s):
    """Agranda todas las medidas (posiciones, tamaños, largos) y la masa de un pedazo de XML."""
    def cambiar(m):
        nombre, valores = m.group(1), m.group(2).split()
        f = s ** 3 if nombre == "mass" else s
        return f'{nombre}="' + " ".join(f"{float(v) * f:.5g}" for v in valores) + '"'
    return re.sub(r'\b(pos|size|fromto|mass)="([^"]*)"', cambiar, xml)


def _robot(i, y, c):
    col, osc = _rgba(c), _rgba(c, 0.7)
    clr = _rgba([min(1, x * 0.6 + 0.4) for x in c])
    pierna = lambda lado, s: f"""
      <body name="muslo_{lado}_{i}" pos="0 {s * 0.055} -0.04">
        <joint name="cadera_y_{lado}_{i}" type="hinge" axis="0 1 0" range="-140 30"/>
        <joint name="cadera_x_{lado}_{i}" type="hinge" axis="1 0 0" range="-30 30"/>
        <geom class="cuerpo" type="capsule" fromto="0 0 0 0 0 -0.14" size="0.042" rgba="{col}" mass="0.5"/>
        <!-- Pierna del jean -->
        <geom class="deco" type="capsule" fromto="0 0 0.01 0 0 -0.145" size="0.048" material="jean"/>
        <geom class="deco" type="box" size="0.002 0.004 0.07" pos="0 {s * 0.046} -0.07" material="costura"/>
        <body name="espinilla_{lado}_{i}" pos="0 0 -0.16">
          <joint name="rodilla_{lado}_{i}" type="hinge" axis="0 1 0" range="0 140"/>
          <geom class="deco" type="sphere" size="0.047" material="jean"/>
          <geom class="cuerpo" type="capsule" fromto="0 0 0 0 0 -0.13" size="0.038" rgba="{col}" mass="0.35"/>
          <geom class="deco" type="capsule" fromto="0 0 0 0 0 -0.04" size="0.046" material="jean"/>
          <!-- Bota de caucho -->
          <geom class="deco" type="capsule" fromto="0 0 -0.035 0 0 -0.145" size="0.045" material="bota"/>
          <geom class="deco" type="cylinder" size="0.047 0.006" pos="0 0 -0.035" material="bota"/>
          <body name="pie_{lado}_{i}" pos="0 0 -0.15">
            <joint name="tobillo_{lado}_{i}" type="hinge" axis="0 1 0" range="-45 80"/>
            <geom class="pie" type="box" size="0.07 0.045 0.017" pos="0.02 0 -0.018" rgba="{osc}" mass="0.15"/>
            <geom class="deco" type="box" size="0.074 0.049 0.019" pos="0.02 0 -0.015" material="bota"/>
            <geom class="deco" type="box" size="0.076 0.051 0.006" pos="0.02 0 -0.031" material="suela"/>
          </body>
        </body>
      </body>"""
    cuerpo = f"""
    <body name="mesa_{i}" pos="{_MESA[0]} {_MESA[1]} 0">
      <geom class="solido" type="box" size="0.05 0.05 {(_Z_TEJO_MESA - 0.015) / 2:.4f}" pos="0 0 {(_Z_TEJO_MESA - 0.015) / 2:.4f}" material="madera"/>
    </body>
    <body name="pelvis_{i}" pos="0 0 {_Z_PELVIS}">
      <freejoint name="raiz_{i}"/>
      <geom class="cuerpo" type="box" size="0.07 0.1 0.045" rgba="{col}" mass="1.2"/>
      <!-- Jean con correa y bolsillos -->
      <geom class="deco" type="box" size="0.075 0.105 0.05" material="jean"/>
      <geom class="deco" type="box" size="0.077 0.107 0.008" pos="0 0 0.044" material="cuero"/>
      <geom class="deco" type="box" size="0.003 0.016 0.011" pos="0.078 0 0.044" material="metal"/>
      <geom class="deco" type="box" size="0.002 0.03 0.022" pos="-0.077 -0.045 0.0" material="jean_oscuro"/>
      <geom class="deco" type="box" size="0.002 0.03 0.022" pos="-0.077 0.045 0.0" material="jean_oscuro"/>
      <geom class="deco" type="box" size="0.002 0.003 0.035" pos="0.077 0 -0.01" material="costura"/>
      {pierna("der", -1)}
      {pierna("izq", 1)}
      <body name="abdomen_{i}" pos="0 0 0.06">
        <joint name="abdomen_z_{i}" type="hinge" axis="0 0 1" range="-45 45"/>
        <joint name="abdomen_y_{i}" type="hinge" axis="0 1 0" range="-30 60"/>
        <geom class="cuerpo" type="box" size="0.065 0.085 0.045" pos="0 0 0.03" rgba="{col}" mass="1.0"/>
        <geom class="deco" type="box" size="0.07 0.09 0.05" pos="0 0 0.03" material="camiseta"/>
        <body name="torso_{i}" pos="0 0 0.1">
          <geom class="cuerpo" type="box" size="0.08 0.11 0.09" pos="0 0 0.04" rgba="{col}" mass="1.8"/>
          <!-- Camiseta amarilla (sin marcas ni escudos) -->
          <geom class="deco" type="box" size="0.085 0.115 0.095" pos="0 0 0.04" material="camiseta"/>
          <geom class="deco" type="box" size="0.0025 0.11 0.0025" pos="0.0855 0 0.0" euler="-25 0 0" material="azul_oscuro"/>
          <geom class="deco" type="box" size="0.0025 0.11 0.0025" pos="0.0855 0 0.04" euler="-25 0 0" material="azul_oscuro"/>
          <geom class="deco" type="box" size="0.0025 0.11 0.0025" pos="0.0855 0 0.08" euler="-25 0 0" material="azul_oscuro"/>
          <geom class="deco" type="box" size="0.087 0.06 0.007" pos="0 0 0.132" material="azul_oscuro"/>
          <geom class="deco" type="box" size="0.003 0.028 0.006" pos="0.087 -0.016 0.118" euler="40 0 0" material="rojo"/>
          <geom class="deco" type="box" size="0.003 0.028 0.006" pos="0.087 0.016 0.118" euler="-40 0 0" material="rojo"/>
          <!-- Cabezota -->
          <geom class="cuerpo" type="box" size="0.11 0.12 0.095" pos="0 0 0.24" rgba="{col}" mass="0.7"/>
          <geom class="deco" type="box" size="0.115 0.13 0.1" pos="0 0 0.24" rgba="{col}"/>
          <site name="cabeza_{i}" pos="0 0 0.24" size="0.01" rgba="0 0 0 0"/>
          <!-- Carita: ojos grandes con brillo, cejas, cachetes y sonrisa abierta -->
          <geom class="deco" type="ellipsoid" size="0.008 0.033 0.038" pos="0.116 -0.048 0.265" material="blanco"/>
          <geom class="deco" type="ellipsoid" size="0.008 0.033 0.038" pos="0.116 0.048 0.265" material="blanco"/>
          <geom class="deco" type="ellipsoid" size="0.008 0.019 0.025" pos="0.121 -0.044 0.261" material="negro"/>
          <geom class="deco" type="ellipsoid" size="0.008 0.019 0.025" pos="0.121 0.052 0.261" material="negro"/>
          <geom class="deco" type="sphere" size="0.0075" pos="0.128 -0.037 0.272" material="blanco"/>
          <geom class="deco" type="sphere" size="0.0075" pos="0.128 0.059 0.272" material="blanco"/>
          <geom class="deco" type="capsule" fromto="0.119 -0.072 0.309 0.12 -0.026 0.315" size="0.008" material="negro"/>
          <geom class="deco" type="capsule" fromto="0.12 0.026 0.315 0.119 0.072 0.309" size="0.008" material="negro"/>
          <geom class="deco" type="ellipsoid" size="0.006 0.024 0.013" pos="0.118 -0.09 0.215" material="cachete"/>
          <geom class="deco" type="ellipsoid" size="0.006 0.024 0.013" pos="0.118 0.09 0.215" material="cachete"/>
          <geom class="deco" type="ellipsoid" size="0.006 0.034 0.012" pos="0.116 0 0.205" material="boca"/>
          <geom class="deco" type="ellipsoid" size="0.006 0.014 0.006" pos="0.119 0 0.197" material="cachete"/>
          <!-- Sombrero vueltiao -->
          <geom class="deco" type="cylinder" size="0.23 0.009" pos="0 0 0.345" material="paja"/>
          <geom class="deco" type="cylinder" size="0.2 0.01" pos="0 0 0.346" material="negro"/>
          <geom class="deco" type="cylinder" size="0.175 0.011" pos="0 0 0.347" material="paja"/>
          <geom class="deco" type="cylinder" size="0.15 0.012" pos="0 0 0.348" material="negro"/>
          <geom class="deco" type="cylinder" size="0.125 0.013" pos="0 0 0.349" material="paja"/>
          <geom class="deco" type="cylinder" size="0.1 0.045" pos="0 0 0.395" material="paja"/>
          <geom class="deco" type="cylinder" size="0.102 0.009" pos="0 0 0.372" material="negro"/>
          <!-- Brazo izquierdo -->
          <body name="hombro_izq_{i}" pos="0 0.14 0.11">
            <joint name="hombro_y_izq_{i}" type="hinge" axis="0 1 0" range="-170 70"/>
            <geom class="deco" type="sphere" size="0.044" material="camiseta"/>
            <geom class="deco" type="capsule" fromto="0 0 -0.01 0 0 -0.06" size="0.041" material="camiseta"/>
            <geom class="deco" type="cylinder" size="0.042 0.006" pos="0 0 -0.07" material="azul_oscuro"/>
            <geom class="cuerpo" type="capsule" fromto="0 0 -0.02 0 0 -0.15" size="0.035" rgba="{col}" mass="0.3"/>
            <body name="codo_izq_{i}" pos="0 0 -0.17">
              <joint name="codo_izq_{i}" type="hinge" axis="0 1 0" range="-140 0"/>
              <geom class="cuerpo" type="capsule" fromto="0 0 0 0 0 -0.12" size="0.032" rgba="{col}" mass="0.2"/>
              <geom class="deco" type="sphere" size="0.04" pos="0 0 -0.145" rgba="{osc}"/>
            </body>
          </body>
          <!-- Brazo derecho: el que agarra y lanza -->
          <body name="hombro_der_{i}" pos="0 -0.14 0.11">
            <joint name="hombro_y_{i}" type="hinge" axis="0 1 0" range="-170 70"/>
            <joint name="hombro_x_{i}" type="hinge" axis="1 0 0" range="-90 20"/>
            <joint name="hombro_z_{i}" type="hinge" axis="0 0 1" range="-60 60"/>
            <geom class="deco" type="sphere" size="0.044" material="camiseta"/>
            <geom class="deco" type="capsule" fromto="0 0 -0.01 0 0 -0.06" size="0.041" material="camiseta"/>
            <geom class="deco" type="cylinder" size="0.042 0.006" pos="0 0 -0.07" material="azul_oscuro"/>
            <geom class="cuerpo" type="capsule" fromto="0 0 -0.02 0 0 -0.15" size="0.035" rgba="{col}" mass="0.3"/>
            <body name="codo_der_{i}" pos="0 0 -0.17">
              <joint name="codo_{i}" type="hinge" axis="0 1 0" range="-140 0"/>
              <geom class="cuerpo" type="capsule" fromto="0 0 0 0 0 -0.12" size="0.032" rgba="{col}" mass="0.2"/>
              <body name="mano_der_{i}" pos="0 0 -0.145">
                <joint name="muneca_{i}" type="hinge" axis="0 1 0" range="-70 70"/>
                <geom class="cuerpo" type="sphere" size="0.04" rgba="{osc}" mass="0.08"/>
                <site name="palma_{i}" pos="0 0 -0.03" size="0.01" rgba="0 0 0 0"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>"""
    cuerpo = _escalar(cuerpo, ESCALA)
    cuerpo = cuerpo.replace(f'name="mesa_{i}" pos="{MESA[0]:.5g} {MESA[1]:.5g} 0"',
                            f'name="mesa_{i}" pos="{MESA[0]:.5g} {y + MESA[1]:.5g} 0"')
    cuerpo = cuerpo.replace(f'name="pelvis_{i}" pos="0 0 {Z_PELVIS:.5g}"',
                            f'name="pelvis_{i}" pos="0 {y} {Z_PELVIS:.5g}"')
    return f"""
    <!-- ======== ROBOT {i} ======== -->
    <geom type="cylinder" size="{0.45 * ESCALA:.3f} 0.004" pos="0 {y} 0.004" rgba="{col}"/>
    {cuerpo}

    <body name="tejo_{i}" pos="{MESA[0]} {y + MESA[1]:.3f} {Z_TEJO_MESA}">
      <freejoint name="tejo_libre_{i}"/>
      <geom name="tejo_{i}" class="tejo" type="cylinder" size="0.035 0.013" mass="0.3" material="metal"/>
      <geom class="deco" type="sphere" size="0.06" rgba="{c[0]:.2f} {c[1]:.2f} {c[2]:.2f} 0.35" material="brillo"/>
    </body>

    <!-- Cancha del robot {i} (se mueve: empieza cerca y se aleja) -->
    <body name="tablero_{i}" pos="{DISTANCIA} {y} 0.45" euler="0 -45 0">
      <geom name="greda_{i}" class="solido" type="box" size="0.45 0.45 0.05" material="greda"/>
      <geom type="box" size="0.5 0.03 0.08" pos="0 0.48 0.02" material="madera"/>
      <geom type="box" size="0.5 0.03 0.08" pos="0 -0.48 0.02" material="madera"/>
      <geom type="box" size="0.03 0.45 0.08" pos="0.48 0 0.02" rgba="{col}"/>
      <geom type="box" size="0.03 0.45 0.08" pos="-0.48 0 0.02" material="madera"/>
      <geom type="cylinder" size="0.08 0.004" pos="0 0 0.052" material="metal"/>
      <geom type="cylinder" size="0.065 0.005" pos="0 0 0.053" material="negro"/>
      <site name="bocin_{i}" pos="0 0 0.05" size="0.01" rgba="0 0 0 0"/>
      <geom name="mecha_{i}_1" type="box" size="0.025 0.02 0.006" pos="0.1 0 0.056" material="blanco"/>
      <geom name="mecha_{i}_2" type="box" size="0.025 0.02 0.006" pos="-0.1 0 0.056" material="blanco"/>
      <geom name="mecha_{i}_3" type="box" size="0.02 0.025 0.006" pos="0 0.1 0.056" material="blanco"/>
      <geom name="mecha_{i}_4" type="box" size="0.02 0.025 0.006" pos="0 -0.1 0.056" material="blanco"/>
      <geom type="box" size="0.45 0.5 0.1" pos="-0.071 0 -0.424" euler="0 45 0" material="madera"/>
    </body>
    <geom type="box" size="8.6 1.0 0.003" pos="9.9 {y} 0.003" material="gravilla_clara"/>
    """


def generar_xml(n, colores=None, escenario=True):
    colores = colores or [COLORES[i % len(COLORES)] for i in range(n)]
    ys = [(i - (n - 1) / 2) * CARRIL for i in range(n)]
    robots = "".join(_robot(i, y, colores[i]) for i, y in enumerate(ys))
    agarres = "".join(f'<weld name="agarre_{i}" body1="mano_der_{i}" body2="tejo_{i}" active="false" solref="0.004 1" solimp="0.99 0.999 0.001"/>'
                      for i in range(n))
    # Los robots ya saben estar de pie: la pelvis queda fija en su sitio, firme
    agarres += "".join(f'<weld name="anclaje_{i}" body1="pelvis_{i}" solref="0.002 1" solimp="0.99 0.999 0.001"/>'
                       for i in range(n))
    fm = FUERZA_MOTORES
    motores = "".join(f'<position name="m_{nom}_{i}" joint="{nom}_{i}" kp="{kp * fm:.4g}" kv="{kp * fm * 0.08:.4g}" '
                      f'forcerange="{-f * fm:.4g} {f * fm:.4g}" forcelimited="true" ctrllimited="false"/>'
                      for i in range(n) for nom, kp, f in MOTORES)
    return f"""
<mujoco model="patio_de_tejo">
  <compiler angle="degree"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <size memory="100M"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="8192" offsamples="4"/>
    <headlight ambient="0.32 0.32 0.3" diffuse="0.3 0.3 0.3" specular="0.05 0.05 0.05"/>
    <map znear="0.01"/>
  </visual>
  <default>
    <joint damping="0.3" armature="0.01" limited="true"/>
    <geom contype="0" conaffinity="0"/>
    <default class="deco"><geom density="0"/></default>
    <default class="solido"><geom contype="1" conaffinity="1" friction="1 0.05 0.01"/></default>
    <default class="cuerpo"><geom contype="2" conaffinity="1" friction="0.9 0.05 0.01"/></default>
    <default class="pie"><geom contype="2" conaffinity="1" friction="1.4 0.05 0.01"/></default>
    <default class="tejo"><geom contype="4" conaffinity="1" friction="1 0.05 0.01"/></default>
  </default>
{ASSETS}
  <worldbody>
    <light directional="true" castshadow="false" dir="0.2 0.1 -1" diffuse="0.3 0.3 0.28"/>
    <light castshadow="true" pos="7 0 4.5" dir="0 0 -1" cutoff="80" exponent="1" diffuse="0.75 0.72 0.62" specular="0.1 0.1 0.1"/>
    <geom name="piso" class="solido" type="plane" size="40 30 0.1" pos="9 0 0" material="gravilla"/>
    {_escenario(n) if escenario else ""}
    {robots}
  </worldbody>
  <equality>{agarres}</equality>
  <actuator>{motores}</actuator>
</mujoco>"""


class MundoTejo(VecEnv):
    """Varios robotcitos en una sola simulación, en el formato que entiende PPO.

    Cada carril tiene su propia fase (self.fase[i]) y su propia distancia de
    cancha (self.dist[i]). modo_visual=True hace que el tejo vuele de verdad y
    se quede clavado; en entrenamiento se calcula dónde cae apenas sale de la mano.
    """
    N_OBS = 80

    def __init__(self, n=6, modo_visual=False, colores=None, semilla=0, escenario=True):
        self.n = n
        self.modo_visual = modo_visual
        self.render_mode = None
        self.rng = np.random.default_rng(semilla)
        self.modelo = mujoco.MjModel.from_xml_string(generar_xml(n, colores, escenario))
        self.datos = mujoco.MjData(self.modelo)
        m, d = self.modelo, self.datos
        ob = mujoco.mjtObj
        nid = lambda tipo, s: mujoco.mj_name2id(m, tipo, s)

        self.ys = np.array([(i - (n - 1) / 2) * CARRIL for i in range(n)])
        self.qpos_raiz = np.array([m.jnt_qposadr[nid(ob.mjOBJ_JOINT, f"raiz_{i}")] for i in range(n)])
        self.qvel_raiz = np.array([m.jnt_dofadr[nid(ob.mjOBJ_JOINT, f"raiz_{i}")] for i in range(n)])
        self.qpos_art = np.array([[m.jnt_qposadr[nid(ob.mjOBJ_JOINT, f"{nom}_{i}")] for nom, _, _ in MOTORES]
                                  for i in range(n)])
        self.qvel_art = np.array([[m.jnt_dofadr[nid(ob.mjOBJ_JOINT, f"{nom}_{i}")] for nom, _, _ in MOTORES]
                                  for i in range(n)])
        jids = [[nid(ob.mjOBJ_JOINT, f"{nom}_{i}") for nom, _, _ in MOTORES] for i in range(n)]
        self.lim_bajo = np.array([[m.jnt_range[j][0] for j in fila] for fila in jids])
        self.lim_alto = np.array([[m.jnt_range[j][1] for j in fila] for fila in jids])
        self.qpos_tejo = np.array([m.jnt_qposadr[nid(ob.mjOBJ_JOINT, f"tejo_libre_{i}")] for i in range(n)])
        self.qvel_tejo = np.array([m.jnt_dofadr[nid(ob.mjOBJ_JOINT, f"tejo_libre_{i}")] for i in range(n)])
        self.id_tejo = np.array([nid(ob.mjOBJ_BODY, f"tejo_{i}") for i in range(n)])
        self.id_pelvis = np.array([nid(ob.mjOBJ_BODY, f"pelvis_{i}") for i in range(n)])
        self.id_torso = np.array([nid(ob.mjOBJ_BODY, f"torso_{i}") for i in range(n)])
        self.id_mano = np.array([nid(ob.mjOBJ_BODY, f"mano_der_{i}") for i in range(n)])
        self.id_tablero = np.array([nid(ob.mjOBJ_BODY, f"tablero_{i}") for i in range(n)])
        self.id_cabeza = np.array([nid(ob.mjOBJ_SITE, f"cabeza_{i}") for i in range(n)])
        self.id_palma = np.array([nid(ob.mjOBJ_SITE, f"palma_{i}") for i in range(n)])
        self.palma_local = self.modelo.site_pos[self.id_palma[0]].copy()   # dónde va el tejo en la mano
        self.id_anclaje = np.array([nid(ob.mjOBJ_EQUALITY, f"anclaje_{i}") for i in range(n)])
        self.solref_anclaje = self.modelo.eq_solref[self.id_anclaje[0]].copy()
        self.id_agarre = np.array([nid(ob.mjOBJ_EQUALITY, f"agarre_{i}") for i in range(n)])
        self.geom_tejo = np.array([nid(ob.mjOBJ_GEOM, f"tejo_{i}") for i in range(n)])
        self.geom_greda = np.array([nid(ob.mjOBJ_GEOM, f"greda_{i}") for i in range(n)])
        self.tejo_de_geom = {g: i for i, g in enumerate(self.geom_tejo)}
        raiz_cuerpo = m.body_rootid
        self.geoms_robot = [[g for g in range(m.ngeom)
                             if m.geom_contype[g] == 2 and raiz_cuerpo[m.geom_bodyid[g]] == self.id_pelvis[i]]
                            for i in range(n)]

        # Geometría de la cancha relativa a su centro (para moverla y calcular caídas)
        mujoco.mj_forward(m, d)
        R = d.xmat[self.id_tablero[0]].reshape(3, 3).copy()
        self.tab_x, self.tab_y, self.tab_normal = R[:, 0], R[:, 1], R[:, 2]
        self.off_bocin = R @ np.array([0, 0, 0.05])
        self.off_mechas = [R @ np.array(p) for p in
                           ([0.1, 0, 0.056], [-0.1, 0, 0.056], [0, 0.1, 0.056], [0, -0.1, 0.056])]

        self.pasos_fisica_por_accion = 10     # el cerebro decide 50 veces por segundo
        # Piernas y tronco se mueven más suave (menos temblor); el brazo de lanzar, rápido.
        self.suavizado = np.tile([0.035 if nom not in ("hombro_y", "hombro_x", "hombro_z", "codo", "muneca")
                                  else 0.07 for nom, _, _ in MOTORES], n)
        self.tiempo_max = {0: 250, 1: 200, 2: 200, 3: 250, 4: 250}   # decisiones por intento
        self.max_vuelo, self.pausa_clavado = 200, 40

        espacio_obs = spaces.Box(-np.inf, np.inf, shape=(self.N_OBS,), dtype=np.float32)
        espacio_acc = spaces.Box(-1.0, 1.0, shape=(N_MOTORES + 2,), dtype=np.float32)
        super().__init__(n, espacio_obs, espacio_acc)

        self.fase = np.full(n, 2)        # empiezan en AGARRAR (ya saben estar de pie)
        self.dist = np.full(n, DIST_INICIAL)
        self.dist_max = np.full(n, DIST_INICIAL)   # la cancha más lejana que ya le toca
        self.vel_salida = np.zeros(n)              # qué tan rápido salió el último tejo
        # Dificultad de la fase PARARSE: 0 = empieza casi de pie, 1 = acostado del todo
        self.dificultad = np.full(n, 0.1)
        self._acciones = np.zeros((n, N_MOTORES + 2))
        self._acc_prev = np.zeros((n, N_MOTORES + 2))
        self.objetivo = np.zeros((n, N_MOTORES))
        self.decision = np.zeros(n, int)
        self.agarrado = np.zeros(n, bool)
        self.soltado = np.zeros(n, bool)
        self.de_pie_cont = np.zeros(n, int)
        self.agarre_cont = np.zeros(n, int)
        self.d_mano_prev = np.zeros(n)
        self.vuelo = np.zeros(n, int)
        self.espera = np.zeros(n, int)
        self.caido = [None] * n
        self.pose_clavada = [None] * n
        self.al_paso_fisica = None
        self.al_caer = None
        for i in range(n):
            self.poner_cancha(i, DIST_INICIAL)

    # ------------------------------------------------------------------
    def poner_fase(self, i, fase, dist=None, dificultad=None):
        """Cambia la fase (y la distancia de cancha y la dificultad) de un carril."""
        self.fase[i] = fase
        if dificultad is not None:
            self.dificultad[i] = dificultad
        if fase >= 4:
            dist = DISTANCIA
        if dist is not None:
            self.dist_max[i] = dist
            self.poner_cancha(i, dist)

    def poner_cancha(self, i, dist):
        self.dist[i] = dist
        self.modelo.body_pos[self.id_tablero[i]] = [dist, self.ys[i], 0.45]

    def _centro_cancha(self, i):
        return np.array([self.dist[i], self.ys[i], 0.45])

    def _a_control(self, i, a):
        """Traduce la decisión del cerebro (-1 a 1) en el ángulo de cada articulación.
        0 = postura de pie, derechito; 1 = el máximo hacia un lado; -1 = el máximo hacia el otro.
        (Así, cuando el cerebro todavía no sabe nada, el robot tiende a quedarse de pie
        en vez de desplomarse.)"""
        a = np.clip(a, -1, 1)
        angulos = np.where(a >= 0, a * self.lim_alto[i], -a * self.lim_bajo[i])
        if self.fase[i] >= 1:
            angulos[PIERNAS] = 0.0      # ya plantado en su puesto: las piernas se quedan derechitas
        return angulos

    def _reiniciar(self, i):
        d, m = self.datos, self.modelo
        q, v = self.qpos_raiz[i], self.qvel_raiz[i]
        d.qvel[v:v + 6] = 0
        d.qvel[self.qvel_art[i]] = 0
        ruido = self.rng.normal(0, 0.05, N_MOTORES)
        d.qpos[self.qpos_art[i]] = np.clip(ruido, self.lim_bajo[i], self.lim_alto[i])
        if self.fase[i] == 3 and not self.modo_visual and not getattr(self, "examen", False):
            # Practica a distancias variadas: la mitad de las veces en su distancia
            # más difícil y la otra mitad en cualquier distancia más cerca. Así aprende
            # a AJUSTAR la fuerza según dónde esté la cancha, en vez de memorizar un solo tiro.
            if self.rng.random() < 0.5:
                self.poner_cancha(i, self.dist_max[i])
            else:
                self.poner_cancha(i, self.rng.uniform(DIST_INICIAL, self.dist_max[i]))
        # En PARARSE el robot está suelto; en las demás fases está plantado en su puesto
        e = self.id_anclaje[i]
        d.eq_active[e] = 0 if self.fase[i] == 0 else 1
        m.eq_solref[e] = self.solref_anclaje
        if self.fase[i] == 0:
            self._postura_caida(i)
        else:
            d.qpos[q:q + 3] = [0, self.ys[i], Z_PELVIS + 0.003]
            d.qpos[q + 3:q + 7] = [1, 0, 0, 0]
        # El tejo vuelve a la mesita
        qt, vt = self.qpos_tejo[i], self.qvel_tejo[i]
        d.qpos[qt:qt + 3] = [MESA[0], self.ys[i] + MESA[1], Z_TEJO_MESA]
        d.qpos[qt + 3:qt + 7] = [1, 0, 0, 0]
        d.qvel[vt:vt + 6] = 0
        d.eq_active[self.id_agarre[i]] = 0
        self.objetivo[i] = d.qpos[self.qpos_art[i]]
        d.ctrl[i * N_MOTORES:(i + 1) * N_MOTORES] = self.objetivo[i]
        self._acciones[i] = 0
        self.decision[i] = self.de_pie_cont[i] = self.agarre_cont[i] = self.vuelo[i] = self.espera[i] = 0
        self.agarrado[i] = self.soltado[i] = False
        self.caido[i] = self.pose_clavada[i] = None
        self.d_mano_prev[i] = -1

    def _postura_caida(self, i):
        """Postura inicial de la fase PARARSE, según la dificultad:
        con dificultad baja empieza agachado o un poco inclinado; con
        dificultad 1 empieza acostado del todo en el piso."""
        d, m = self.datos, self.modelo
        a = self.rng.uniform(0.85, 1.0)      # siempre empieza (casi) acostado
        # Agacharse (cadera, rodillas y tobillos doblados)
        b = self.rng.uniform(0, 1) * min(1.0, a * 1.5)
        if getattr(self, "acostado_hacia", None):   # juego completo: siempre acostado del todo, estirado
            a, b = 1.0, 0.0
        art = self.qpos_art[i]
        for k, angulo in [(2, -1.3 * b), (6, -1.3 * b), (4, 2.0 * b), (8, 2.0 * b),
                          (5, -0.5 * b), (9, -0.5 * b), (1, 0.6 * b)]:
            d.qpos[art[k]] = np.clip(angulo + self.rng.normal(0, 0.05), self.lim_bajo[i][k], self.lim_alto[i][k])
        # Inclinarse (sobre todo hacia atrás, a veces de lado o de frente)
        theta = a * np.pi / 2
        dire = getattr(self, "acostado_hacia", None) or \
            self.rng.choice(["atras", "frente", "lado"], p=[0.7, 0.15, 0.15])
        eje = {"atras": [0, -1, 0], "frente": [0, 1, 0], "lado": [self.rng.choice([-1, 1]), 0, 0]}[dire]
        q_inc = np.array([np.cos(theta / 2), *(np.sin(theta / 2) * np.array(eje))])
        yaw = self.rng.normal(0, 0.3)
        q_yaw = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, q_yaw, q_inc)
        q = self.qpos_raiz[i]
        d.qpos[q:q + 3] = [-0.05, self.ys[i], 1.0]
        d.qpos[q + 3:q + 7] = quat
        # Bajarlo hasta que su punto más bajo toque el piso
        mujoco.mj_kinematics(m, d)
        z_min = min(self._punto_mas_bajo(g) for g in self.geoms_robot[i])
        d.qpos[q + 2] += 0.003 - z_min

    def plantar(self, i, suave=True):
        """El robot, ya de pie, se acomoda en su puesto frente a la cancha y queda
        firme ahí (como un jugador que se planta antes de lanzar)."""
        e = self.id_anclaje[i]
        self.modelo.eq_solref[e] = [0.25, 1.0] if suave else self.solref_anclaje
        self.datos.eq_active[e] = 1

    def ayuda(self, i):
        """Cuánta ayuda le da la cuerda al robot (1 = mucha, 0 = ninguna)."""
        return max(0.0, 1.0 - self.dificultad[i]) if self.fase[i] == 0 else 0.0

    def _cuerda_de_ayuda(self):
        """En la fase PARARSE, una 'cuerda' invisible jala el pecho del robot hacia
        arriba y lo endereza, como un papá ayudando a un bebé. A medida que el robot
        mejora, la cuerda jala cada vez menos, hasta que se para solo."""
        d = self.datos
        for i in range(self.n):
            b = self.id_torso[i]
            ayuda = self.ayuda(i)
            if ayuda <= 0:
                d.xfrc_applied[b] = 0
                continue
            z = d.xipos[b][2]
            vz = d.cvel[b][5]
            fuerza = ayuda * np.clip(300.0 * (Z_TORSO - z) - 30.0 * vz, 0.0, 110.0)
            R = d.xmat[b].reshape(3, 3)
            eje = R[:, 2]                                   # hacia dónde apunta el tronco
            torque = ayuda * (30.0 * np.cross(eje, [0, 0, 1]) - 3.0 * d.cvel[b][:3])
            d.xfrc_applied[b] = [0, 0, fuerza, *torque]

    def _punto_mas_bajo(self, g):
        d, m = self.datos, self.modelo
        p, R, s = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
        t = m.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_SPHERE:
            return p[2] - s[0]
        if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            return p[2] - abs(R[2, 2]) * s[1] - s[0]
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            return p[2] - abs(R[2, 0]) * s[0] - abs(R[2, 1]) * s[1] - abs(R[2, 2]) * s[2]
        return p[2] - m.geom_rbound[g]

    # ------------------------------------------------------------------
    def _medidas(self, i):
        d = self.datos
        cabeza = d.site_xpos[self.id_cabeza[i]]
        R = d.xmat[self.id_torso[i]].reshape(3, 3)
        derecho = R[2, 2]                         # 1 = tronco vertical
        d_mano = float(np.linalg.norm(d.site_xpos[self.id_palma[i]] - d.xpos[self.id_tejo[i]]))
        return cabeza[2], derecho, d_mano

    def _observar(self, i):
        d = self.datos
        q, v = self.qpos_raiz[i], self.qvel_raiz[i]
        Rp = d.xmat[self.id_pelvis[i]].reshape(3, 3)
        pelvis = d.qpos[q:q + 3]
        rel = lambda p: Rp.T @ (p - pelvis)
        palma = d.site_xpos[self.id_palma[i]]
        fase = np.zeros(5)
        fase[self.fase[i]] = 1
        rango = self.lim_alto[i] - self.lim_bajo[i]
        return np.concatenate([
            [pelvis[2]], Rp[2, :], Rp[0, :],                       # altura, gravedad y frente
            Rp.T @ d.qvel[v:v + 3], d.qvel[v + 3:v + 6] / 5,      # velocidades del cuerpo
            d.qpos[self.qpos_art[i]], d.qvel[self.qvel_art[i]] / 10,
            2 * (d.ctrl[i * N_MOTORES:(i + 1) * N_MOTORES] - self.lim_bajo[i]) / rango - 1,
            rel(palma), Rp.T @ (d.xpos[self.id_tejo[i]] - palma),
            [float(self.agarrado[i])], rel(self._centro_cancha(i)) / 20,
            fase, [self.decision[i] / self.tiempo_max[self.fase[i]]],
        ]).astype(np.float32)

    # ---------- dónde cae el tejo (parábola) ----------
    def predecir_caida(self, i):
        qt, vt = self.qpos_tejo[i], self.qvel_tejo[i]
        p0, v0 = self.datos.qpos[qt:qt + 3].copy(), self.datos.qvel[vt:vt + 3].copy()
        self.vel_salida[i] = float(np.linalg.norm(v0))
        g = np.array([0, 0, -9.81])
        pos = lambda t: p0 + v0 * t + 0.5 * g * t * t
        t_piso = (v0[2] + np.sqrt(max(v0[2] ** 2 + 2 * 9.81 * max(p0[2] - 0.015, 0), 0))) / 9.81
        c0 = self._centro_cancha(i)
        a, b = 0.5 * self.tab_normal @ g, self.tab_normal @ v0
        c = self.tab_normal @ (p0 - c0) - 0.065
        disc = b * b - 4 * a * c
        if disc >= 0:
            for t in sorted([(-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)]):
                if 0 < t < t_piso:
                    p = pos(t)
                    r = p - c0
                    if abs(r @ self.tab_x) <= 0.45 and abs(r @ self.tab_y) <= 0.45:
                        return "greda", p
        return "piso", pos(t_piso)

    def _resultado_tiro(self, i, donde, pos):
        c0 = self._centro_cancha(i)
        distancia = float(np.linalg.norm(pos - (c0 + self.off_bocin)))
        puntos = 0
        if donde == "greda":
            emb = distancia < 0.08
            mecha = any(np.linalg.norm(pos - (c0 + o)) < 0.065 for o in self.off_mechas)
            puntos = 9 if (emb and mecha) else 6 if emb else 3 if mecha else 0
        r = 20 - 2 * min(distancia, 20.0) + (5 if donde == "greda" else 0) + 3 * puntos
        # Premio por lanzar con fuerza (hasta la velocidad que necesita esa cancha).
        # Empuja al robot a descubrir que, si echa el brazo atrás primero, llega más lejos.
        v_necesaria = np.sqrt(9.81 * self.dist[i]) + 1.0
        r += 0.6 * min(self.vel_salida[i], v_necesaria)
        return r, {"resultado": donde, "distancia": distancia, "puntos": puntos,
                   "dist_cancha": float(self.dist[i])}

    def _revisar_caidas_tejo(self):
        d = self.datos
        for k in range(d.ncon):
            g1, g2 = d.contact.geom[k]
            for g, otro in ((g1, g2), (g2, g1)):
                i = self.tejo_de_geom.get(g)
                if i is not None and self.soltado[i] and self.caido[i] is None:
                    self.caido[i] = "greda" if otro == self.geom_greda[i] else "piso"

    # ---------- agarrar y soltar ----------
    def _mano(self, i, cerrar):
        d, m = self.datos, self.modelo
        if self.soltado[i]:
            return
        if not self.agarrado[i] and cerrar:
            if np.linalg.norm(d.site_xpos[self.id_palma[i]] - d.xpos[self.id_tejo[i]]) < ALCANCE_AGARRE:
                # El tejo queda SIEMPRE en el mismo sitio de la palma, como lo agarra un
                # jugador de verdad. (Antes quedaba pegado donde cayera: a veces en la punta
                # de los dedos, a veces atravesado, y así el mismo lanzamiento podía caer
                # 5 metros más allá o más acá.)
                Rm = d.xmat[self.id_mano[i]].reshape(3, 3)
                pos_rel = self.palma_local.copy()
                qrel = np.array([1.0, 0.0, 0.0, 0.0])
                e = self.id_agarre[i]
                m.eq_data[e][3:6] = pos_rel
                m.eq_data[e][6:10] = qrel
                d.eq_active[e] = 1
                # Ponerlo de una vez en la palma, moviéndose junto con la mano
                qt, vt = self.qpos_tejo[i], self.qvel_tejo[i]
                d.qpos[qt:qt + 3] = d.xpos[self.id_mano[i]] + Rm @ pos_rel
                d.qpos[qt + 3:qt + 7] = d.xquat[self.id_mano[i]]
                vel = np.zeros(6)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.id_mano[i], vel, 0)
                d.qvel[vt:vt + 3] = vel[3:]
                d.qvel[vt + 3:vt + 6] = 0
                self.agarrado[i] = True
        elif self.agarrado[i] and not cerrar:
            d.eq_active[self.id_agarre[i]] = 0
            self.agarrado[i] = False
            self.soltado[i] = True

    # ------------------------------------------------------------------
    def reset(self):
        mujoco.mj_resetData(self.modelo, self.datos)
        for i in range(self.n):
            self._reiniciar(i)
        mujoco.mj_forward(self.modelo, self.datos)
        return np.stack([self._observar(i) for i in range(self.n)])

    def step_async(self, acciones):
        self._acc_prev = self._acciones.copy()
        self._acciones = np.clip(acciones, -1, 1)

    def step_wait(self):
        d = self.datos
        recien_soltado = np.zeros(self.n, bool)
        # La mano tiene dos controles: "agarrar" (si es positivo y la mano está
        # cerca del tejo, lo toma) y "soltar" (si es positivo mientras lo tiene,
        # el número dice EN QUÉ MOMENTO exacto de los próximos 20 ms abre la mano,
        # así puede soltar el tejo con precisión de milisegundos).
        sub_soltar = np.full(self.n, -1)
        for i in range(self.n):
            a_agarrar, a_soltar = self._acciones[i, N_MOTORES], self._acciones[i, N_MOTORES + 1]
            if self.agarrado[i]:
                # En AGARRAR todavía no se suelta (solo hay que sostenerlo firme).
                # Para lanzar, tiene que decidirlo con convicción (más de 0.3), así un
                # temblorcito de la mano no bota el tejo.
                if self.fase[i] >= 3 and a_soltar > UMBRAL_SOLTAR:
                    fraccion = (a_soltar - UMBRAL_SOLTAR) / (1 - UMBRAL_SOLTAR)
                    sub_soltar[i] = min(int(fraccion * self.pasos_fisica_por_accion),
                                        self.pasos_fisica_por_accion - 1)
            elif a_agarrar > 0:
                self._mano(i, True)
            self.objetivo[i] = self._a_control(i, self._acciones[i, :N_MOTORES])
        objetivo = self.objetivo.flatten()

        for paso in range(self.pasos_fisica_por_accion):
            for i in np.where(sub_soltar == paso)[0]:
                self._mano(i, False)
                recien_soltado[i] = True
            d.ctrl[:] += self.suavizado * (objetivo - d.ctrl)
            self._cuerda_de_ayuda()
            mujoco.mj_step(self.modelo, d)
            if self.modo_visual:
                self._revisar_caidas_tejo()
                for i in range(self.n):
                    if self.pose_clavada[i] is not None:
                        qt, vt = self.qpos_tejo[i], self.qvel_tejo[i]
                        d.qpos[qt:qt + 7] = self.pose_clavada[i]
                        d.qvel[vt:vt + 6] = 0
            if self.al_paso_fisica:
                self.al_paso_fisica()

        mujoco.mj_forward(self.modelo, d)
        rec = np.zeros(self.n, np.float32)
        fin = np.zeros(self.n, bool)
        infos = [{} for _ in range(self.n)]
        for i in range(self.n):
            self.decision[i] += 1
            r, f, info = self._evaluar(i, recien_soltado[i])
            rec[i], fin[i], infos[i] = r, f, info

        obs = np.zeros((self.n, self.N_OBS), np.float32)
        reinicio = False
        for i in range(self.n):
            if fin[i]:
                infos[i]["terminal_observation"] = self._observar(i)
                infos[i]["fase"] = int(self.fase[i])
                self._reiniciar(i)
                reinicio = True
        if reinicio:
            mujoco.mj_forward(self.modelo, d)
        for i in range(self.n):
            obs[i] = self._observar(i)
        return obs, rec, fin, infos

    # ---------- recompensas de cada fase ----------
    def _evaluar(self, i, recien_soltado):
        fase = self.fase[i]
        cabeza, derecho, d_mano = self._medidas(i)
        de_pie = cabeza > 0.7 and derecho > 0.85
        caido = cabeza < 0.45 or derecho < 0.5
        se_acabo = self.decision[i] >= self.tiempo_max[fase]
        esfuerzo = 0.002 * float(np.sum(np.square(self._acciones[i, :N_MOTORES])))
        # "Moverse como loco" cuesta: cambios bruscos de decisión, articulaciones y
        # tronco moviéndose rápido.
        v = self.qvel_raiz[i]
        vel_cuerpo = float(np.linalg.norm(self.datos.qvel[v:v + 2]))
        giro_cuerpo = float(np.linalg.norm(self.datos.qvel[v + 3:v + 6]))
        brusco = float(np.sum(np.square(self._acciones[i, :N_MOTORES] - self._acc_prev[i, :N_MOTORES])))
        vel_art = float(np.sum(np.square(self.datos.qvel[self.qvel_art[i][:10]])))   # piernas y tronco
        temblor = 0.01 * brusco + 0.0005 * vel_art
        quieto = vel_cuerpo < 0.3 and giro_cuerpo < 1.5

        if fase == 0 and getattr(self, "pararse_libre", False):
            return 0.0, False, {}          # modo juego completo: el levantador decide cuándo termina
        if fase == 0:  # PARARSE
            # Cada instante que NO está de pie cuesta un poquito: así le conviene
            # pararse rápido. Y para que cuente, tiene que quedarse de pie QUIETO un segundo.
            r = (min(cabeza / Z_CABEZA, 1.0) - 1.0) + 0.5 * (derecho - 1.0) - esfuerzo - temblor
            if de_pie:
                r += 0.3 * (1.0 if quieto else 0.0) - 0.1 * giro_cuerpo
            self.de_pie_cont[i] = self.de_pie_cont[i] + 1 if (de_pie and quieto) else 0
            if self.de_pie_cont[i] >= 40:
                return r + 20, True, {"exito": True}
            return r, se_acabo, ({"exito": False} if se_acabo else {})

        if caido and not (self.modo_visual and self.soltado[i]):
            if self.soltado[i]:   # se cayó después de lanzar: el tiro ya se contó
                return -10.0, True, {}
            return -10.0, True, {"exito": False, "resultado": "se cayó"}
        if fase == 1:  # EQUILIBRIO: quedarse de pie y QUIETO el mayor tiempo posible
            r = (1.0 + 0.5 * derecho - 0.5 * vel_cuerpo - 0.3 * giro_cuerpo
                 + (0.5 if quieto else 0.0) - esfuerzo - 2 * temblor)
            self.de_pie_cont[i] = self.de_pie_cont[i] + 1 if quieto else 0
            if se_acabo:   # cuenta como éxito si terminó de pie y quieto
                return r, True, {"exito": self.de_pie_cont[i] >= 40}
            return r, False, {}

        # En las demás fases, mantenerse de pie da un premio pequeñito: lo importante
        # es agarrar y lanzar, no alargar el intento.
        vivo = 0.05 * derecho - esfuerzo - temblor

        # Acercar la mano al tejo (premio por cada centímetro que se acerca)
        acercar = 0.0
        if not self.agarrado[i] and not self.soltado[i]:
            if self.d_mano_prev[i] >= 0:
                acercar = 10 * (self.d_mano_prev[i] - d_mano)
            self.d_mano_prev[i] = d_mano
        r = vivo + acercar
        if self.agarrado[i]:
            self.agarre_cont[i] += 1
            if self.agarre_cont[i] == 1:
                r += 5

        if fase == 2:  # AGARRAR
            if self.agarrado[i] and self.agarre_cont[i] >= 25:
                return r + 20, True, {"exito": True}
            if recien_soltado:
                return r - 5, True, {"exito": False}
            return r, se_acabo, ({"exito": False} if se_acabo else {})

        # LANZAR y MOÑONA
        if not self.modo_visual:
            if recien_soltado:
                # Calculamos ya dónde va a caer el tejo y le damos el premio...
                rt, info = self._resultado_tiro(i, *self.predecir_caida(i))
                info["exito"] = info["resultado"] == "greda"
                self.vuelo[i] = 1
                return r + rt, False, info
            if self.soltado[i]:
                # ...pero tiene que seguir de pie un ratico después de lanzar
                self.vuelo[i] += 1
                return (vivo + 2.0, True, {}) if self.vuelo[i] >= 20 else (vivo, False, {})
            if se_acabo:
                return r - 5, True, {"exito": False, "resultado": "no lanzó"}
            return r, False, {}
        # Modo visual: el tejo vuela de verdad
        if self.soltado[i] and self.pose_clavada[i] is None:
            self.vuelo[i] += 1
            if self.caido[i] is None and self.vuelo[i] >= self.max_vuelo:
                self.caido[i] = "piso"
            if self.caido[i] is not None:
                pos = self.datos.xpos[self.id_tejo[i]].copy()
                _, info = self._resultado_tiro(i, self.caido[i], pos)
                qt = self.qpos_tejo[i]
                self.pose_clavada[i] = self.datos.qpos[qt:qt + 7].copy()
                self.espera[i] = self.pausa_clavado
                if self.al_caer:
                    self.al_caer(i, pos, info)
                return 0.0, False, info
            return 0.0, False, {}
        if self.pose_clavada[i] is not None:
            self.espera[i] -= 1
            return 0.0, self.espera[i] <= 0, {}
        return r, se_acabo, ({"exito": False, "resultado": "no lanzó"} if se_acabo else {})

    # Funciones que pide la interfaz VecEnv
    def close(self):
        pass

    def get_attr(self, nombre_attr, indices=None):
        return [getattr(self, nombre_attr)] * len(list(self._get_indices(indices)))

    def set_attr(self, nombre_attr, valor, indices=None):
        setattr(self, nombre_attr, valor)

    def env_method(self, metodo, *args, indices=None, **kwargs):
        return [getattr(self, metodo)(*args, **kwargs) for _ in self._get_indices(indices)]

    def env_is_wrapped(self, clase, indices=None):
        return [False] * len(list(self._get_indices(indices)))
