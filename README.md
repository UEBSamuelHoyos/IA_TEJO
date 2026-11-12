# IA TEJO — Robots que aprenden a jugar tejo 🇨🇴

Proyecto de aprendizaje por refuerzo: seis robots humanoides en un patio de tejo
simulado con física real (MuJoCo) aprenden a **levantarse del piso como una persona,
agarrar el tejo, lanzarlo a la cancha oficial de 18,5 m** y a **jugar con estrategia**
en partidas por equipos y en un torneo individual.

![Robots en el patio](docs/robots_grandes.png)

## Qué hace

| Parte | Qué aprenden | Método | Archivo para verlo |
|---|---|---|---|
| Lanzar | 5 decisiones por tiro (brazo atrás, instante de soltar, cintura, apuntar, fuerza) | Método de Entropía Cruzada (CEM) | `ver_final.py` |
| Puntería | Apuntar al bocín o a cualquiera de las 4 mechas | Modelo de cómo se mueve el punto de caída + corrección práctica | — |
| **A. Multiagente: partida por equipos** | Estrategia de cada jugador (a qué apuntar según cómo va la mano) | Autojuego (self-play) con CEM, 2 equipos de 3 | `ver_partida.py` |
| **B. Multiagente: el cuerpo** | Levantarse como persona: piernas, tronco, brazos y equilibrio son agentes que se coordinan | Coevolución cooperativa por etapas | `ver_final.py` |
| Torneo individual | Estrategia propia de cada robot contra los otros 5 | Autojuego con CEM | `ver_torneo.py` |

### El cerebro de la estrategia
Una red neuronal por robot (una por cada uno de sus 3 tejos de la mano): **11 entradas**
(mechas vivas, qué tan cerca quedó su tejo y el del rival, si tiene la mano, tejos que le
quedan, marcador) → **5 salidas** (bocín, mecha 1–4) → **softmax** → apunta al más alto.

### Levantarse como persona (parte B)
Acostado boca abajo → cuatro apoyos → **pierna derecha adelante** (la izquierda sostiene)
→ **la izquierda trae el pie junto a la otra** → pasar el peso de las manos a los pies →
de pie, solo, sin estar fijo. Cada paso tiene una meta medible (postura estable, carga en
los pies, centro de masa sobre los pies).

![Jugada completa](docs/jugada_completa.png)

### Torneo
Fase de grupos en 5 jornadas (3 partidos a la vez), tabla de posiciones, semifinales,
tercer puesto y final, todo en 3D. Las mechas **estallan** cuando las pega un tejo.

![Tabla](docs/tv_tabla.png) ![Llaves](docs/tv_llaves.png)

## Instalación

Requiere Python 3.10 o más reciente.

```bash
pip install -r requirements.txt
```

## Cómo usarlo

Todos los archivos deben estar en la misma carpeta.

```bash
py ver_final.py          # los 6 robots: se levantan, agarran el tejo y lanzan a 18,5 m
py ver_partida.py        # partida por equipos AZUL vs AMARILLO
py ver_torneo.py         # torneo individual completo en 3D
py torneo.py             # simula un torneo en la terminal (2 segundos)
```

(En Linux o Mac usa `python` en vez de `py`.)

### Volver a entrenar

```bash
py entrenar_final.py          # pararse (versión con piernas iguales) y lanzar
py entrenar_estilos.py        # estilo propio de levantarse para cada robot (largo: 1-2 h)
py medir_tiros.py             # 30 tiros reales por robot y objetivo -> muestras_tiros.json
py entrenar_partida.py        # estrategias de los equipos (parte A)
py torneo.py --entrenar       # estrategias del torneo individual
```

## Archivos

| Archivo | Para qué |
|---|---|
| `mundo_tejo.py` | El mundo físico: robots, tejo, canchas, reglas de puntaje |
| `escenario.py`, `letreros.py` | El patio (galpón, carteles, televisor) |
| `lanzador.py`, `punteria.py` | Cómo lanza y apunta cada robot |
| `levantador_humano.py`, `cuerpo_multiagente.py` | Levantarse como persona (parte B) |
| `jugador.py` | Une levantarse + plantarse + agarrar + lanzar |
| `partida.py`, `entrenar_partida.py`, `ver_partida.py`, `tablero_partida.py` | Partida por equipos (parte A) |
| `torneo.py`, `ver_torneo.py`, `tablero_torneo.py` | Torneo individual |
| `lanzadores.json` | Lo aprendido para lanzar y la puntería de cada robot |
| `levantarse_humano.json` | Lo aprendido para levantarse |
| `estrategias.json`, `estrategias_torneo.json` | Redes de estrategia entrenadas |
| `muestras_tiros.json` | Tiros reales de cada robot (física) usados para entrenar estrategias |
| `entrenar.py`, `entrenador.py`, `graficas.py`, `ver.py` | Versión inicial con PPO (controla las 17 articulaciones directamente) y la ventana 3D |

## Lo que aprendimos en el camino

- Controlar 17 articulaciones 50 veces por segundo con PPO no logró lanzar con precisión:
  los robots se estancaban en 6 m.
- Con un robot pequeño (80 cm), soltar el tejo 2 milisegundos antes o después cambiaba la
  caída en 7 m; al agrandarlo al tamaño de una persona la sensibilidad bajó 10 veces.
- Un mismo lanzamiento caía con ±4,5 m de diferencia porque el tejo quedaba agarrado en
  posiciones distintas y el brazo rebotaba; al fijar el agarre y amortiguar los motores
  bajó a ±0,12 m.
- Elegir **parámetros del movimiento** (primitivas parametrizadas) en vez de controlar
  cada articulación permitió aprender a lanzar en minutos.
- Para levantarse como persona hizo falta darle al robot rangos humanos de cadera (140°)
  y tobillo (80°), y aprender por etapas entre posturas estables.

## Simplificaciones (para ser honestos)

- Para agarrar y lanzar, el robot ya de pie se planta en su marca.
- En partidas y torneo cada robot lanza en su propio carril; la "cancha compartida" es la
  greda del televisor, donde se juntan los tejos según dónde cayó cada uno.
- Agarrar el tejo de la mesita es un movimiento programado.
