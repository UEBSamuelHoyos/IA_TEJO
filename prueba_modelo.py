"""
Paso 1: comprobar que el modelo funciona.
Hace un lanzamiento "a mano" (sin IA): echa el brazo atrás, lo balancea
adelante y suelta el tejo. Así verificamos que el humanoide tiene fuerza
suficiente para llegar a la cancha antes de empezar a entrenar.
"""
import numpy as np
import mujoco

modelo = mujoco.MjModel.from_xml_path("tejo_humanoide.xml")
datos = mujoco.MjData(modelo)

# Atajos útiles
act = {modelo.actuator(i).name: i for i in range(modelo.nu)}
id_agarre = mujoco.mj_name2id(modelo, mujoco.mjtObj.mjOBJ_EQUALITY, "agarre")
id_tejo = mujoco.mj_name2id(modelo, mujoco.mjtObj.mjOBJ_BODY, "tejo")
id_greda = mujoco.mj_name2id(modelo, mujoco.mjtObj.mjOBJ_GEOM, "greda")
id_piso = mujoco.mj_name2id(modelo, mujoco.mjtObj.mjOBJ_GEOM, "piso")
id_hombro = modelo.joint("hombro_y").qposadr[0]


def toca(geom_a, geom_b):
    """¿Hay contacto entre estos dos geoms?"""
    for c in datos.contact[: datos.ncon]:
        if {c.geom1, c.geom2} == {geom_a, geom_b}:
            return True
    return False


def lanzamiento_de_prueba(angulo_soltar_grados=-35, fuerza=1.0, grabar=None):
    mujoco.mj_resetData(modelo, datos)
    datos.eq_active[id_agarre] = 1
    id_geom_tejo = modelo.body(id_tejo).geomadr[0]
    soltado, fase = False, "atras"
    vel_salida = None

    for paso in range(int(4.0 / modelo.opt.timestep)):
        angulo = np.degrees(datos.qpos[id_hombro])

        if fase == "atras":
            # Echar el brazo atrás y flexionar un poco el tronco
            datos.ctrl[act["m_hombro_y"]] = 0.6
            datos.ctrl[act["m_abdomen_y"]] = 0.3
            if angulo > 55:
                fase = "adelante"
        elif fase == "adelante":
            # Balanceo fuerte hacia adelante
            datos.ctrl[act["m_hombro_y"]] = -fuerza
            datos.ctrl[act["m_abdomen_y"]] = -0.5
            if not soltado and angulo < angulo_soltar_grados:
                datos.eq_active[id_agarre] = 0  # ¡soltar!
                soltado = True

        mujoco.mj_step(modelo, datos)
        if grabar is not None and paso % 8 == 0:
            grabar(datos)

        if soltado and vel_salida is None:
            v = np.zeros(6)
            mujoco.mj_objectVelocity(modelo, datos, mujoco.mjtObj.mjOBJ_BODY, id_tejo, v, 0)
            vel_salida = np.linalg.norm(v[3:])

        if soltado and (toca(id_geom_tejo, id_greda) or toca(id_geom_tejo, id_piso)):
            donde = "GREDA" if toca(id_geom_tejo, id_greda) else "piso"
            return datos.xpos[id_tejo].copy(), donde, vel_salida

    return datos.xpos[id_tejo].copy(), "no cayó", vel_salida


if __name__ == "__main__":
    print(f"Modelo cargado: {modelo.nu} motores, {modelo.njnt} articulaciones\n")
    print("ángulo  fuerza | velocidad salida | cae en x (m) | sobre")
    for ang in [-20, -35, -50]:
        for f in [0.6, 1.0]:
            pos, donde, v = lanzamiento_de_prueba(ang, f)
            print(f"{ang:5d}°   {f:4.1f}  |   {v:6.2f} m/s      |   {pos[0]:6.2f}     | {donde}")
