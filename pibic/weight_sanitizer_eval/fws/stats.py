"""Estatistica pareada para comparar M0 (original) com cada variante.

Tudo e PAREADO: o mesmo item/token e avaliado nos dois modelos, entao a
variancia entre itens se cancela. Funcoes:
  * mcnemar_exact      -- acerto/erro por item (MMLU, GSM8K, prompts proprios)
  * paired_bootstrap   -- IC 95% de uma diferenca de medias (acuracia, NLL)
  * delta_ppl          -- variacao percentual de perplexidade a partir de NLL
  * noninferiority     -- decisao com margens PRE-REGISTRADAS em config
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.stats import binomtest


def mcnemar_exact(base: Sequence[bool], new: Sequence[bool]) -> dict:
    b = sum(1 for x, y in zip(base, new) if x and not y)   # piorou
    c = sum(1 for x, y in zip(base, new) if not x and y)   # melhorou
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return {"n": len(base), "worse": b, "better": c, "p_value": p}


def paired_bootstrap(base: Sequence[float], new: Sequence[float],
                     n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> dict:
    a, b = np.asarray(base, float), np.asarray(new, float)
    if a.shape != b.shape:
        raise ValueError("amostras pareadas precisam ter o mesmo tamanho")
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"mean_diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def delta_ppl(nll_base: Sequence[float], nll_new: Sequence[float], **kw) -> dict:
    """NLL por token (log natural). PPL = exp(mean NLL); IC via bootstrap da NLL."""
    a, b = np.asarray(nll_base, float), np.asarray(nll_new, float)
    ppl_a, ppl_b = math.exp(a.mean()), math.exp(b.mean())
    bs = paired_bootstrap(a, b, **kw)
    to_pct = lambda dn: (math.exp(dn) - 1) * 100       # PPL_b/PPL_a = exp(dNLL)
    return {"ppl_base": ppl_a, "ppl_new": ppl_b,
            "delta_pct": (ppl_b - ppl_a) / ppl_a * 100,
            "delta_pct_ci": (to_pct(bs["ci_low"]), to_pct(bs["ci_high"]))}


def noninferiority(ppl: dict | None, acc: dict | None,
                   max_ppl_increase_pct: float, max_acc_drop_pp: float) -> dict:
    """Nao-inferior se o LIMITE SUPERIOR do IC de piora fica dentro da margem.

    Usar a media pontual seria o erro classico: com n pequeno qualquer patch
    'passa'. O IC e quem carrega a incerteza.
    """
    verdict, reasons = True, []
    if ppl is not None:
        worst = ppl["delta_pct_ci"][1]
        ok = worst <= max_ppl_increase_pct
        verdict &= ok
        reasons.append(f"PPL pior caso IC95 {worst:+.3f}% {'<=' if ok else '>'} {max_ppl_increase_pct}%")
    if acc is not None:
        worst = -acc["ci_low"] * 100
        ok = worst <= max_acc_drop_pp
        verdict &= ok
        reasons.append(f"acuracia pior caso IC95 -{worst:.2f}pp {'<=' if ok else '>'} {max_acc_drop_pp}pp")
    return {"non_inferior": bool(verdict), "reasons": reasons}
