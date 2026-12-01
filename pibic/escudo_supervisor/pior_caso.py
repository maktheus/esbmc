# -*- coding: utf-8 -*-
"""Reproduz o pior caso de malha_fechada.c (mesma fisica, passo a passo) para ilustrar o contraexemplo.

O rastro impresso pelo ESBMC 6.8 no Windows traz valores incoerentes (nivel negativo), embora o veredito seja
valido; esta simulacao deterministica mostra a trajetoria que viola a propriedade: vazao maxima sempre, ruido do
sensor sempre -NOISE (sensor subestima) e o LLM sempre respondendo HOLD.
Uso: python pior_caso.py  -> pior_caso.json
"""
import json

LMAX, QMAX, QOUT, NOISE = 1000, 20, 40, 5


def simula(T, passos=40):
    nivel = T + NOISE          # nivel real logo acima do limiar...
    leitura = nivel - NOISE    # ...mas o sensor (ruido -NOISE) le exatamente T: o escudo ainda nao reage
    p1 = p2 = valvula = 0      # 0 = HOLD, 1 = OPEN
    traj = []
    for k in range(passos):
        cmd = 1 if leitura > T else 0          # escudo; LLM responde HOLD
        valvula, p2, p1 = p2, p1, cmd
        nivel = max(0, nivel + QMAX - (QOUT if valvula else 0))
        traj.append({"passo": k, "leitura": leitura, "cmd": cmd, "valvula": valvula, "nivel": nivel})
        leitura = nivel - NOISE
    return traj


out = {}
for T in (1000, 950, 940, 935, 900):
    tr = simula(T)
    pico = max(p["nivel"] for p in tr)
    out[T] = {"pico": pico, "transborda": pico > LMAX, "trajetoria": tr[:12]}
    print(f"T={T}: pico {pico} {'TRANSBORDA' if pico > LMAX else 'ok'}")
json.dump(out, open("pior_caso.json", "w", encoding="utf-8"), indent=1)
