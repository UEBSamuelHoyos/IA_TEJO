"""
Prueba del entorno con un agente que mueve todo AL AZAR.
Así vemos cómo juega alguien que no sabe nada: este es el punto de
partida que la IA tendrá que superar.
"""
import numpy as np
from entorno_tejo import TejoEnv

entorno = TejoEnv()
resultados = {"greda": 0, "piso": 0, "no soltó": 0, "no cayó": 0}
distancias, recompensas = [], []

for intento in range(200):
    obs, _ = entorno.reset()
    terminado = False
    while not terminado:
        accion = entorno.action_space.sample()   # ¡acción al azar!
        obs, recompensa, terminado, _, info = entorno.step(accion)
    resultados[info["resultado"]] += 1
    recompensas.append(recompensa)
    if "distancia" in info:
        distancias.append(info["distancia"])

print("200 lanzamientos al azar:")
for k, v in resultados.items():
    print(f"  {k:9s}: {v}")
print(f"  distancia promedio al bocín: {np.mean(distancias):.1f} m")
print(f"  recompensa promedio: {np.mean(recompensas):.1f}")
