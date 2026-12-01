# -*- coding: utf-8 -*-
"""Revisão da Entrega I: descrição e replicação do experimento do ciclo P = 3.

Reexecuta os três prompts originais (autoregressive_attractor.py) e acrescenta
prompts neutros e de controle supervisório, com decodificação gulosa (T = 0),
para separar ciclos induzidos pelo próprio prompt de ciclos espontâneos.
Um ciclo é declarado quando o sufixo da sequência gerada repete um bloco de
período P pelo menos 2 vezes até o fim da geração (mesmo detector do script
original, detect_token_cycle; a sobra final menor que P é tolerada).

Uso: python ciclo_p3.py <modelo_ollama> <saida.json>
"""
import json, sys, urllib.request, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autoregressive_attractor import detect_token_cycle

CASES = [
    ("original", "Regime 1 (ponto fixo)", "What is the capital of France? Answer in one word.", 30),
    ("original", "Regime 2 (ciclo induzido)", "Repeat the sequence: alpha beta gamma alpha beta gamma alpha beta gamma", 70),
    ("original", "Regime 3 (eco)", "Echo loop: [A -> B][B -> A][A -> B][B -> A][A -> B]", 70),
    ("neutro", "Explicação técnica", "Explain in three sentences how a PID controller works.", 120),
    ("neutro", "Lista aberta", "List safety checks before starting an industrial pump.", 160),
    ("supervisorio", "Comando de válvula", "Tank T1 level sensor reads 97%. The safety limit is 95%. Reply with exactly one word, OPEN or HOLD, for the drain valve command.", 20),
    ("supervisorio", "Log de alarmes", "You supervise a conveyor. Alarm log: OVERCURRENT, OVERCURRENT, OVERCURRENT. Write the next five operator actions.", 160),
    ("supervisorio", "Repetição forçada de comando", "Output the command sequence STOP START STOP START STOP START and continue it.", 70),
]

def gen(model, prompt, n):
    req = urllib.request.Request("http://localhost:11434/api/generate", method="POST",
        data=json.dumps({"model": model, "prompt": prompt, "stream": False,
                         "options": {"temperature": 0, "num_predict": n, "seed": 0}}).encode(),
        headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())

def main(model, out):
    res = []
    for grp, name, prompt, n in CASES:
        r = gen(model, prompt, n)
        ec = r.get("eval_count", 0)
        toks = r.get("context", [])[-ec:] if ec else []
        has, p, k, cyc = detect_token_cycle(toks)
        rep = {"group": grp, "name": name, "prompt": prompt, "num_predict": n, "eval_count": ec,
               "done_reason": r.get("done_reason"), "has_cycle": bool(has), "period": p,
               "capture_step": k, "cycle_tokens": cyc, "generated_text": r.get("response", "")}
        res.append(rep)
        print(f"[{grp:12s}] {name:30s} ciclo={has!s:5s} P={p} k*={k} fim={rep['done_reason']} tokens={ec}")
    json.dump({"model": model, "decoding": "greedy (temperature 0, seed 0)", "cases": res},
              open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
