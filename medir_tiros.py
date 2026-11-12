"""
Cada robot lanza 30 veces a cada objetivo (bocín y las 4 mechas), con el temblor
natural del pulso, en el patio de la partida (física real). Guarda dónde cayó cada
tejo en muestras_tiros.json, que usa entrenar_partida.py.

    py medir_tiros.py       (unos 2 minutos)
"""
import json, time
import numpy as np
from punteria import Simulador, objetivos
from partida import OBJETIVOS
from escenario import NOMBRES
d=json.load(open('lanzadores.json')); rng=np.random.default_rng(0)
PULSO=np.array([1.5,0.03,0.4,0.4,1.5])     # temblor natural del pulso en cada parámetro
muestras={}; t0=time.time()
for n in NOMBRES[:6]:
    sim=Simulador(NOMBRES.index(n)); muestras[n]={}
    for o in OBJETIVOS:
        p=np.array(d[n]['punteria'][o]['parametros']); caidas=[]
        for _ in range(30):
            c,res=sim.lanzar(p+PULSO*rng.standard_normal(5))
            caidas.append(c.tolist() if res=='greda' else None)
        muestras[n][o]=caidas
    print(n, 'listo', round(time.time()-t0), 's', flush=True)
json.dump({'pulso':PULSO.tolist(),'muestras':muestras,'mechas':{k:v.tolist() for k,v in objetivos(sim).items() if 'mecha' in k}},open('muestras_tiros.json','w'))
# qué tanto aciertan
from partida import Reglas
reglas=Reglas([objetivos(sim)[f'mecha {k}'] for k in range(1,5)])
for n in NOMBRES[:6]:
    r=[]
    for o in OBJETIVOS:
        pts=[reglas.puntos_tiro(None if c is None else np.array(c),[1,1,1,1])[0] for c in muestras[n][o]]
        r.append(f'{o}: {np.mean(pts):.1f} pts')
    print(n, ' | '.join(r))
