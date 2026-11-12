"""
Los 6 robots YA ENTRENADOS jugando tejo COMPLETO en la cancha oficial de 18,5 m.

Cada uno usa lo que aprendió (lanzadores.json, creado con entrenar_final.py):
empieza acostado boca abajo, se levanta, se planta en su puesto, agarra el tejo
de la mesita y lanza con su propio estilo. Después vuelve a empezar.
El televisor lleva la cuenta de tiros en la greda y moñonas de cada uno.

    py ver_final.py

CONTROLES (con la ventana 3D seleccionada)
  Barra espaciadora : velocidad (normal -> x2 -> x4 -> cámara lenta -> súper lenta)
  Enter             : cambiar de cámara (general, detrás de los jugadores, desde las canchas)
  Mouse             : clic izquierdo = girar, derecho = mover, rueda = zoom
"""
import json, os, sys, time
import numpy as np
import ver
from escenario import NOMBRES, DISTANCIA
from jugador import Jugador
import letreros


class VentanaFinal(ver.Ventana):
    def __init__(self, archivo="lanzadores.json"):
        if not os.path.exists(archivo):
            sys.exit("No encuentro lanzadores.json. Ponlo en esta misma carpeta "
                     "(o créalo con: py entrenar_final.py)")
        datos = json.load(open(archivo, encoding="utf-8"))
        super().__init__()
        m = self.mundo
        self.jugadores = []
        for i in range(m.n):
            nombre = NOMBRES[i % len(NOMBRES)]
            self.jugadores.append(Jugador(datos[nombre]["pararse"], datos[nombre]["parametros"], nombre))
            self.estados[i] = {"fase": 4, "dist": DISTANCIA, "mononas": 0, "tasa": 0.0,
                               "tiros": 0, "greda": 0}

    def _trabajador(self):
        """Solo actualiza el televisor (aquí no hay cerebros que cargar)."""
        ultimo = None
        while self.vivo:
            celebracion = self.celebrado_por if time.time() < self.celebrando_hasta else None
            clave = (celebracion, tuple((e.get("mononas"), e.get("tiros")) for e in self.estados))
            if clave != ultimo:
                ultimo = clave
                self.tv_imagen_nueva = letreros.pantalla_tv(self.estados, celebracion)
            time.sleep(0.5)

    def correr(self):
        m = self.mundo
        m.reset()
        for i in range(m.n):
            self.jugadores[i].empezar(m, i)          # todos arrancan acostados en el piso
        while self.visor.is_running():
            acciones = np.stack([self.jugadores[i].accion(m, i) for i in range(m.n)])
            _, _, hecho, infos = m.step(acciones)
            for i, info in enumerate(infos):
                e = self.estados[i]
                if info.get("resultado") in ("greda", "piso"):
                    e["tiros"] += 1
                    e["greda"] += info["resultado"] == "greda"
                    e["tasa"] = e["greda"] / e["tiros"]
                    if info.get("puntos") == 9:          # ¡moñona! fiesta en el televisor
                        e["mononas"] += 1
                        self.celebrado_por = NOMBRES[i % len(NOMBRES)]
                        self.celebrando_hasta = time.time() + 3
                if hecho[i]:                         # ya lanzó: al piso otra vez y vuelve a empezar
                    self.jugadores[i].empezar(m, i)
                e["fase"] = int(m.fase[i])
        self.vivo = False


if __name__ == "__main__":
    if os.name == "nt":   # Windows: prioridad alta para que la ventana vaya fluida
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x8000)
    print(__doc__)
    try:
        VentanaFinal().correr()
    except KeyboardInterrupt:
        pass
