"""
El escenario del patio de tejo: galpón, paredes, techo, afiches y materiales.
(Lo usa mundo_tejo.py para armar el mundo completo.)
"""
import numpy as np

CARRIL = 3.0          # metros entre un jugador y otro
DISTANCIA = 18.5      # distancia reglamentaria a la cancha
COLORES = [
    (0.20, 0.55, 0.95), (0.95, 0.25, 0.25), (0.30, 0.80, 0.30),
    (1.00, 0.60, 0.15), (0.65, 0.35, 0.90), (0.95, 0.85, 0.20),
    (0.20, 0.80, 0.80), (0.95, 0.45, 0.70),
]
NOMBRES = ["Azul", "Rojo", "Verde", "Naranja", "Morado", "Amarillo", "Cian", "Rosa"]


def _rgba(c, oscuro=1.0):
    return f"{c[0]*oscuro:.2f} {c[1]*oscuro:.2f} {c[2]*oscuro:.2f} 1"


def _escenario(n):
    """El patio de tejo: techo de zinc, columnas de guadua, paredes amarillo-azul-rojo."""
    W = n * CARRIL / 2 + 1.5           # media anchura del galpón
    X0, X1 = -6.5, DISTANCIA + 3.0     # frente y fondo
    L, XC = (X1 - X0) / 2, (X1 + X0) / 2
    g = []
    a = g.append
    # Piso: concreto para lanzar
    a(f'<geom type="box" size="2.6 {W} 0.006" pos="-1.4 0 0.006" material="concreto"/>')
    # Paredes con los colores de la bandera (azul abajo, rojo, amarillo arriba)
    for nombre, (z0, z1) in [("azul", (0, 1.2)), ("rojo", (1.2, 1.38)), ("amarillo", (1.38, 3.6))]:
        h, zc = (z1 - z0) / 2, (z1 + z0) / 2
        a(f'<geom type="box" size="0.15 {W + 0.15} {h}" pos="{X1} 0 {zc}" material="{nombre}"/>')
        for s in (-1, 1):
            a(f'<geom type="box" size="{L} 0.15 {h}" pos="{XC} {s * W} {zc}" material="{nombre}"/>')
    # Televisor en la pared del fondo (la pantalla se dibuja desde ver.py)
    a(f'<geom type="box" size="0.08 1.45 0.82" pos="{X1 - 0.24} 0 2.35" material="negro"/>')
    a(f'<geom type="plane" size="1.33 0.72 0.1" pos="{X1 - 0.33} 0 2.35" xyaxes="0 -1 0 0 0 1" material="pantalla_tv"/>')
    a(f'<geom type="box" size="0.15 0.08 0.25" pos="{X1 - 0.2} 0 1.4" material="negro"/>')
    # Afiches y letreros de la cervecería (los dibuja letreros.py)
    yp = W - 0.16
    a(f'<geom type="plane" size="3.2 0.8 0.1" pos="9 {yp:.2f} 2.85" xyaxes="1 0 0 0 0 1" material="mural_cerveza"/>')
    a(f'<geom type="plane" size="4.8 0.8 0.1" pos="9 {yp - 0.01:.2f} 1.55" xyaxes="1 0 0 0 0 1" material="tira_afiches"/>')
    a(f'<geom type="plane" size="1.3 0.65 0.1" pos="1.5 {yp:.2f} 2.3" xyaxes="1 0 0 0 0 1" material="cartel_botellas"/>')
    a(f'<geom type="plane" size="0.7 0.875 0.1" pos="16.5 {yp:.2f} 2.2" xyaxes="1 0 0 0 0 1" material="cartel_refajo"/>')
    yn = -W + 0.16
    a(f'<geom type="plane" size="1.3 0.65 0.1" pos="2.5 {yn:.2f} 2.4" xyaxes="-1 0 0 0 0 1" material="cartel_patio"/>')
    a(f'<geom type="plane" size="3.2 0.8 0.1" pos="9 {yn:.2f} 2.85" xyaxes="-1 0 0 0 0 1" material="mural_cerveza"/>')
    a(f'<geom type="plane" size="1.3 0.65 0.1" pos="15.5 {yn:.2f} 2.4" xyaxes="-1 0 0 0 0 1" material="cartel_reglas"/>')
    a(f'<geom type="plane" size="1.3 0.65 0.1" pos="{X1 - 0.16} -5.2 2.45" xyaxes="0 -1 0 0 0 1" material="cartel_botellas"/>')
    a(f'<geom type="plane" size="0.7 0.875 0.1" pos="{X1 - 0.16} 5.2 2.3" xyaxes="0 -1 0 0 0 1" material="cartel_refajo"/>')
    # Columnas de guadua con sus nudos
    xs = np.linspace(X0 + 2, X1 - 1, 5)
    for x in xs:
        for s in (-1, 1):
            yy = s * (W - 1.0)
            a(f'<geom type="cylinder" size="0.09 2.1" pos="{x:.2f} {yy} 2.1" material="guadua"/>')
            for z in np.arange(0.5, 4.2, 0.6):
                a(f'<geom type="cylinder" size="0.1 0.02" pos="{x:.2f} {yy} {z:.2f}" material="guadua_nudo"/>')
        # vigas de guadua que cruzan
        a(f'<geom type="capsule" fromto="{x:.2f} {-W} 4.15 {x:.2f} {W} 4.15" size="0.07" material="guadua"/>')
    for s in (-1, 1):
        a(f'<geom type="capsule" fromto="{X0} {s * (W - 1.0)} 4.2 {X1} {s * (W - 1.0)} 4.2" size="0.07" material="guadua"/>')
    # Techo de zinc a dos aguas
    ang = np.degrees(np.arctan(0.9 / W))
    for s in (-1, 1):
        a(f'<geom type="box" size="{L + 0.5} {W / 2 + 0.7} 0.02" pos="{XC} {s * W / 2} 4.75" '
          f'euler="{-s * ang:.2f} 0 0" material="zinc"/>')
        for k in np.arange(-L, L, 0.5):   # ondulaciones de la lámina
            a(f'<geom type="box" size="0.03 {W / 2 + 0.7} 0.01" pos="{XC + k:.2f} {s * W / 2} 4.72" '
              f'euler="{-s * ang:.2f} 0 0" material="zinc_oscuro"/>')
    # Bombillos colgando
    for x in xs[:-1] + 3:
        a(f'<geom type="capsule" fromto="{x:.2f} 0 5.1 {x:.2f} 0 4.35" size="0.008" material="negro"/>')
        a(f'<geom type="sphere" size="0.07" pos="{x:.2f} 0 4.3" material="bombillo"/>')
    # Banderines de Colombia
    colores = ["amarillo", "amarillo", "azul", "rojo"]
    for yy in (-W / 2, W / 2):
        a(f'<geom type="capsule" fromto="{X0 + 1} {yy:.2f} 3.85 {X1 - 0.5} {yy:.2f} 3.85" size="0.006" material="negro"/>')
        for k, x in enumerate(np.arange(X0 + 1.3, X1 - 0.5, 0.45)):
            a(f'<geom type="box" size="0.004 0.1 0.1" pos="{x:.2f} {yy:.2f} 3.78" euler="45 0 0" '
              f'material="{colores[k % 4]}"/>')
    # Banca y canastas de bebidas junto a la pared
    yb = W - 0.45
    a(f'<geom type="box" size="1.5 0.2 0.03" pos="4 {yb} 0.45" material="madera"/>')
    for x in (2.7, 5.3):
        a(f'<geom type="box" size="0.04 0.18 0.21" pos="{x} {yb} 0.21" material="madera"/>')
    for k, x in enumerate([7.5, 7.5, 8.05]):
        z = 0.15 if k != 1 else 0.45
        a(f'<geom type="box" size="0.25 0.18 0.15" pos="{x} {yb} {z}" material="canasta"/>')
        for bx in (-0.15, -0.05, 0.05, 0.15):
            for by in (-0.09, 0.09):
                a(f'<geom type="cylinder" size="0.03 0.06" pos="{x + bx:.2f} {yb + by:.2f} {z + 0.18:.2f}" material="botella"/>')
    return "\n    ".join(g)




ASSETS = """  <asset>
    <texture name="cielo" type="skybox" builtin="gradient" rgb1="0.55 0.78 1" rgb2="0.95 0.98 1" width="512" height="512"/>
    <texture name="gravilla" type="2d" builtin="flat" mark="random" random="0.35" rgb1="0.6 0.6 0.58" markrgb="0.42 0.42 0.4" width="512" height="512"/>
    <material name="gravilla" texture="gravilla" texrepeat="12 12"/>
    <texture name="gravilla2" type="2d" builtin="flat" mark="random" random="0.3" rgb1="0.68 0.66 0.62" markrgb="0.5 0.49 0.46" width="512" height="512"/>
    <material name="gravilla_clara" texture="gravilla2" texrepeat="10 2"/>
    <material name="concreto" rgba="0.78 0.74 0.68 1"/>
    <material name="greda" rgba="0.55 0.36 0.24 1" specular="0.1"/>
    <material name="madera" rgba="0.5 0.33 0.18 1"/>
    <material name="metal" rgba="0.7 0.72 0.75 1" specular="0.9" shininess="0.8"/>
    <material name="negro" rgba="0.08 0.08 0.08 1" specular="0.3"/>
    <material name="blanco" rgba="0.97 0.97 0.97 1"/>
    <material name="paja" rgba="0.93 0.86 0.66 1"/>
    <material name="camisa" rgba="0.95 0.95 0.92 1"/>
    <material name="pantalon" rgba="0.33 0.28 0.22 1"/>
    <material name="alpargata" rgba="0.92 0.9 0.84 1"/>
    <material name="cuero" rgba="0.35 0.2 0.1 1"/>
    <material name="brillo" emission="0.8" specular="0"/>
    <material name="amarillo" rgba="0.98 0.8 0.08 1"/>
    <material name="azul" rgba="0.1 0.22 0.6 1"/>
    <material name="rojo" rgba="0.8 0.1 0.12 1"/>
    <material name="guadua" rgba="0.76 0.63 0.36 1" specular="0.2"/>
    <material name="guadua_nudo" rgba="0.55 0.43 0.22 1"/>
    <material name="zinc" rgba="0.62 0.64 0.66 1" specular="0.5" shininess="0.5"/>
    <material name="zinc_oscuro" rgba="0.5 0.52 0.54 1"/>
    <material name="bombillo" rgba="1 0.95 0.7 1" emission="1"/>
    <material name="cachete" rgba="1 0.55 0.6 1"/>
    <material name="boca" rgba="0.45 0.12 0.1 1"/>
    <texture name="pantalla_tv" type="2d" builtin="flat" width="640" height="344" rgb1="0.05 0.08 0.18"/>
    <material name="pantalla_tv" texture="pantalla_tv" texrepeat="1 1" emission="0.9"/>
    <texture name="mural_cerveza" type="2d" builtin="flat" width="1024" height="256" rgb1="1 0.8 0.1"/>
    <material name="mural_cerveza" texture="mural_cerveza" texrepeat="1 1" emission="0.3"/>
    <texture name="tira_afiches" type="2d" builtin="flat" width="1536" height="256" rgb1="0.1 0.2 0.6"/>
    <material name="tira_afiches" texture="tira_afiches" texrepeat="1 1" emission="0.3"/>
    <texture name="cartel_botellas" type="2d" builtin="flat" width="512" height="256" rgb1="0.1 0.2 0.6"/>
    <material name="cartel_botellas" texture="cartel_botellas" texrepeat="1 1" emission="0.3"/>
    <texture name="cartel_refajo" type="2d" builtin="flat" width="512" height="640" rgb1="0.1 0.2 0.6"/>
    <material name="cartel_refajo" texture="cartel_refajo" texrepeat="1 1" emission="0.3"/>
    <texture name="cartel_patio" type="2d" builtin="flat" width="512" height="256" rgb1="0.1 0.2 0.6"/>
    <material name="cartel_patio" texture="cartel_patio" texrepeat="1 1" emission="0.3"/>
    <texture name="cartel_reglas" type="2d" builtin="flat" width="512" height="256" rgb1="1 0.8 0.1"/>
    <material name="cartel_reglas" texture="cartel_reglas" texrepeat="1 1" emission="0.3"/>
    <material name="canasta" rgba="0.95 0.75 0.1 1"/>
    <material name="botella" rgba="0.35 0.18 0.05 1" specular="0.6"/>
    <texture name="jean" type="2d" builtin="flat" mark="random" random="0.25" rgb1="0.2 0.31 0.55" markrgb="0.3 0.42 0.66" width="64" height="64"/>
    <material name="jean" texture="jean" texrepeat="3 3"/>
    <material name="jean_oscuro" rgba="0.13 0.2 0.38 1"/>
    <material name="costura" rgba="0.85 0.6 0.25 1"/>
    <material name="camiseta" rgba="0.99 0.84 0.05 1" specular="0.15"/>
    <material name="azul_oscuro" rgba="0.08 0.12 0.35 1"/>
    <material name="bota" rgba="0.06 0.06 0.07 1" specular="0.7" shininess="0.8"/>
    <material name="suela" rgba="0.95 0.85 0.35 1"/>
  </asset>"""
