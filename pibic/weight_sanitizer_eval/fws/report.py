"""Agrega logs de prompts: acuracia, taxa de resposta vazia e McNemar vs M0.

Saida em Markdown, pronta para o relatorio. Cada celula vem de um log JSONL;
se o log nao existe, a celula nao existe -- nada de "A medir" preenchido a mao.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from .stats import mcnemar_exact, paired_bootstrap


def load(paths: list[Path]) -> list[dict]:
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return rows


def table(rows: list[dict]) -> str:
    key = lambda r: (r["case"], r["budget"], r["repeat"])
    by_v = defaultdict(dict)
    for r in rows:
        by_v[r["variant"]][key(r)] = r
    if "M0" not in by_v:
        return "sem M0: nada a comparar\n"
    base = by_v["M0"]
    lines = ["| Variante | Orcamento | n | Acuracia | Vazias | Delta vs M0 (IC95) | McNemar p | piorou/melhorou |",
             "|---|---|---|---|---|---|---|---|"]
    budgets = sorted({r["budget"] for r in rows})
    for vid in sorted(by_v):
        for b in budgets:
            keys = [k for k in by_v[vid] if k[1] == b and k in base]
            if not keys:
                continue
            new = [by_v[vid][k]["correct"] for k in keys]
            old = [base[k]["correct"] for k in keys]
            empty = sum(by_v[vid][k]["empty"] for k in keys) / len(keys)
            acc = sum(new) / len(new)
            if vid == "M0":
                lines.append(f"| M0 | {b} | {len(keys)} | {acc:.3f} | {empty:.2%} | — | — | — |")
                continue
            bs = paired_bootstrap([float(x) for x in old], [float(x) for x in new])
            mc = mcnemar_exact(old, new)
            lines.append(f"| {vid} | {b} | {len(keys)} | {acc:.3f} | {empty:.2%} | "
                         f"{bs['mean_diff']:+.3f} [{bs['ci_low']:+.3f}, {bs['ci_high']:+.3f}] | "
                         f"{mc['p_value']:.3g} | {mc['worse']}/{mc['better']} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(table(load([Path(p) for p in sys.argv[1:]])))
