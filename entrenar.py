"""
EL PROGRAMA PRINCIPAL. Abre todo:

  - Un entrenador por cada robot (cada uno con su propio cerebro, a su ritmo)
  - La ventana 3D (ver.py), donde ves a todos aprendiendo a la vez
  - La ventana de gráficas (graficas.py)

    py entrenar.py            -> sigue desde donde iba
    py entrenar.py --nuevo    -> borra todo y empiezan desde cero (acostados)

Para detener todo: Ctrl + C en esta terminal (lo aprendido queda guardado).
"""
import os, sys, glob, time, subprocess

N_ROBOTS = 6

if __name__ == "__main__":
    if "--nuevo" in sys.argv:
        for archivo in glob.glob("cerebro_*.zip") + glob.glob("estado_*.json") + glob.glob("normalizador_*.npz"):
            os.remove(archivo)
        print("Todo borrado: los robots empiezan desde cero.\n")

    procesos = [subprocess.Popen([sys.executable, "entrenador.py", str(i)]) for i in range(N_ROBOTS)]
    time.sleep(2)
    procesos.append(subprocess.Popen([sys.executable, "ver.py"]))
    procesos.append(subprocess.Popen([sys.executable, "graficas.py"]))
    print("Entrenando a los 6 robots... (Ctrl + C para detener todo)\n", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nDeteniendo y guardando... espera unos segundos.")
        for p in procesos:
            try:
                p.wait(timeout=15)
            except Exception:
                p.terminate()
