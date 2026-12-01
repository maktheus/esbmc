# -*- coding: utf-8 -*-
"""Resumo da campanha da Entrega IV rodada na máquina Jabil.

Lê só os logs brutos de runs/<RUN>/ (llama-perplexity b12800) e produz:
  resultados.json  -> todos os números, com IC e testes pareados contra M0
  resultados.md    -> tabela gerada (nenhum número digitado à mão)
Critério pré-registrado (Entrega V): não inferior se o limite superior do IC95 do aumento de PPL
for <= 1% e o limite inferior do IC95 da variação de acurácia for >= -1 p.p.

Uso: python gpu/jabil/analyze_jabil.py <pasta_do_run>
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fws import ppl as P, mc_eval as MC, stats as S

TASKS = ["hellaswag", "winogrande", "mmlu"]

def read(f: Path) -> str:
    """Logs do PowerShell 5 ('*>') saem em UTF-16 LE com BOM."""
    if not f.exists():
        return ""
    b = f.read_bytes()
    t = b.decode("utf-16") if b[:2] in (bytes([0xFF, 0xFE]), bytes([0xFE, 0xFF])) else b.decode("utf-8", "replace")
    # o PowerShell relê a saída UTF-8 do llama.cpp como cp850: "±" vira "┬▒" e "Δ" vira "╬ö"
    return t.replace("┬▒", "±").replace("╬ö", "Δ")

def main(run: Path):
    var = sorted({p.name.split(".")[0] for p in run.glob("M*.ppl.log")})
    res = {}
    for v in var:
        r = {"ppl": P.parse(read(run / f"{v}.ppl.log"))}
        for t in TASKS:
            log = read(run / f"{v}.{t}.log")
            m = MC.FINAL.search(log)
            r[t] = {"items": MC.per_item(log), "final": float(m[1]) if m else None}
            r[t]["n"] = len(r[t]["items"]); r[t]["acc"] = (sum(r[t]["items"]) / r[t]["n"]) if r[t]["n"] else None
        res[v] = r
    base = res.get("M0")
    out = {"run": str(run), "variants": {}}
    for v, r in res.items():
        o = {"ppl": r["ppl"]}
        pooled_b, pooled_n = [], []
        for t in TASKS:
            o[t] = {k: r[t][k] for k in ("n", "acc", "final")}
            if v != "M0" and base and base[t]["n"] and r[t]["n"]:
                n = min(base[t]["n"], r[t]["n"])
                a, b = base[t]["items"][:n], r[t]["items"][:n]
                o[t]["mcnemar_vs_M0"] = S.mcnemar_exact(a, b)
                pooled_b += a; pooled_n += b
        if v != "M0" and pooled_b:
            acc = S.paired_bootstrap([float(x) for x in pooled_b], [float(x) for x in pooled_n])
            o["acc_pooled_diff_vs_M0"] = acc
            pp = {"delta_pct_ci": r["ppl"]["delta_ppl_pct_ci95"]} if "delta_ppl_pct_ci95" in r["ppl"] else None
            o["noninferiority"] = S.noninferiority(pp, acc, 1.0, 1.0)
        out["variants"][v] = o
    (run / "resultados.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    L = ["| Variante | PPL | ΔPPL vs M0 (IC95) | KL média | mesmo top-1 | HellaSwag | Winogrande | MMLU | Δacc agregada (IC95) | Não inferior |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for v, o in out["variants"].items():
        p = o["ppl"]
        d = f"{p['delta_ppl_pct']:+.3f}% [{p['delta_ppl_pct_ci95'][0]:+.3f}; {p['delta_ppl_pct_ci95'][1]:+.3f}]" if "delta_ppl_pct" in p else "—"
        kl = f"{p['kld_mean']:.5f}" if "kld_mean" in p else "—"
        st = f"{p['same_top_pct']:.2f}%" if "same_top_pct" in p else "—"
        acc = lambda t: (f"{100*o[t]['acc']:.1f}% (n={o[t]['n']})" if o[t]["acc"] is not None else "—") + \
            (f", p={o[t]['mcnemar_vs_M0']['p_value']:.3f}" if "mcnemar_vs_M0" in o[t] else "")
        ad = o.get("acc_pooled_diff_vs_M0")
        ads = f"{100*ad['mean_diff']:+.2f} p.p. [{100*ad['ci_low']:+.2f}; {100*ad['ci_high']:+.2f}]" if ad else "—"
        ni = ("sim" if o["noninferiority"]["non_inferior"] else "não") if "noninferiority" in o else             ("controle M0×M0" if v.endswith("rep") else "referência")
        ppl = f"{p.get('ppl', float('nan')):.4f}"
        L.append(f"| {v} | {ppl} | {d} | {kl} | {st} | {acc('hellaswag')} | {acc('winogrande')} | {acc('mmlu')} | {ads} | {ni} |")
    (run / "resultados.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

if __name__ == "__main__":
    main(Path(sys.argv[1]))
