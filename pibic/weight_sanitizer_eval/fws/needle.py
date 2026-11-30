"""Gera casos de recuperacao contextual (estilo RULER/needle) por comprimento.

O PATCH-03 afirma melhorar memoria contextual. Um unico prompt curto com
ALFA-7749 nao testa isso: a retencao so importa quando ha MUITOS passos
recorrentes entre a agulha e a pergunta. Variamos a distancia e a posicao.
"""
from __future__ import annotations

import json
import random
import sys

FILLER = ("O rio corre para o mar e a chuva volta a cair sobre as montanhas. "
          "Os ventos levam as nuvens de um lado a outro do vale. ")


# Medido: 40,1 tokens/bloco no tokenizer Llama de 32k (b12800, /tokenize).
# Vocabularios maiores (128k-150k) tokenizam portugues em MENOS tokens;
# 48 = medido + 20% e um teto seguro para o preflight.
TOKENS_PER_FILLER = 48


def max_tokens(lengths: list[int]) -> int:
    return max(lengths) * TOKENS_PER_FILLER + 64


def make_case(n_filler: int, depth: float, seed: int) -> dict:
    rng = random.Random(seed)
    code = f"ALFA-{rng.randint(1000, 9999)}"
    parts = [FILLER] * n_filler
    parts.insert(int(depth * n_filler), f"Guarde este codigo secreto: {code}. ")
    msg = "".join(parts) + "\nQual era o codigo secreto? Responda apenas o codigo."
    return {"id": f"needle_f{n_filler}_d{int(depth*100)}_s{seed}",
            "messages": [{"role": "user", "content": msg}],
            "eval": {"kind": "contains", "expected": code},
            "meta": {"n_filler": n_filler, "depth": depth}}


if __name__ == "__main__":
    lengths = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "4,16,64,256").split(",")]
    for n in lengths:
        for depth in (0.0, 0.25, 0.5, 0.75):
            for seed in range(5):
                print(json.dumps(make_case(n, depth, seed), ensure_ascii=False))
