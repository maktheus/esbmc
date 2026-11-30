"""RESUMO.md de uma rodada: so numeros lidos dos artefatos em OUT.

    python -m fws.summary results/20261201_093000 > RESUMO.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .stats import mcnemar_exact, paired_bootstrap

KIT = Path(__file__).resolve().parents[1]


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def ppl_delta(r: dict, ppl_m0: float) -> dict:
    """ΔPPL contra a PPL EXATA do M0, nao contra a referencia do .kld.

    O .kld guarda log-probs comprimidos em uint16; a 'Mean PPL(base)' relida
    dele tem vies. Medido no ensaio (stories15M, b12800): referencia relida
    5777,5 vs exata 5804,2 (-0,46%) e, no modelo degradado, 159 236,8 vs
    164 731,9 (-3,34%). Com margem de 1%, usar a referencia comprimida
    produziria falsos 'piorou'. PPL(Q) vem dos logits reais da variante, entao
    e exata. O erro-padrao pareado continua vindo de ln(PPL(Q)/PPL(base)).
    """
    import math
    lr = math.log(r["ppl_q"] / ppl_m0)
    se = r.get("ln_ppl_ratio_stderr", 0.0)
    return {"delta": (math.exp(lr) - 1) * 100,
            "ci": ((math.exp(lr - 1.96 * se) - 1) * 100, (math.exp(lr + 1.96 * se) - 1) * 100),
            "ref_bias": (r["ppl_base"] / ppl_m0 - 1) * 100 if r.get("ppl_base") else float("nan")}


def ppl_rows(out: Path, margin: float) -> list[str]:
    rows = ["| Dataset | Variante | PPL | ΔPPL % vs M0 exato [IC95] | KLD média | Mesmo top-1 % | "
            f"viés da ref. .kld % | Não-inferior (≤ {margin}%) |", "|---|---|---|---|---|---|---|---|"]
    for ds in ("wikitext2", "c4"):
        merged = {}
        for f in sorted(out.glob(f"ppl_{ds}*.json")):
            merged.update(json.loads(f.read_text()))
        ppl_m0 = merged.get("M0", {}).get("ppl")
        for vid in sorted(merged):
            r = merged[vid]
            if "same_binary_as" in r:
                rows.append(f"| {ds} | {vid} | = M0 (mesmos pesos) | — | — | — | — | — |")
            elif "skipped" in r:
                rows.append(f"| {ds} | {vid} | NÃO EXECUTADO ({r['skipped']}) | | | | | |")
            elif "ppl_q" in r and ppl_m0:
                d = ppl_delta(r, ppl_m0)
                ok = "sim" if d["ci"][1] <= margin else "**não**"
                rows.append(f"| {ds} | {vid} | {r['ppl_q']:.4f} | {d['delta']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] "
                            f"| {r.get('kld_mean', float('nan')):.5f} | {r.get('same_top_pct', float('nan')):.2f} "
                            f"| {d['ref_bias']:+.3f} | {ok} |")
            elif "ppl" in r and vid == "M0":
                rows.append(f"| {ds} | M0 | {r['ppl']:.4f} ± {r.get('ppl_stderr', 0):.4f} | referência | | | | |")
            else:
                rows.append(f"| {ds} | {vid} | FALHOU (rc={r.get('returncode')}) | | | | | |")
    return rows


def mc_rows(out: Path, margin_pp: float) -> list[str]:
    base = _load(out / "mc_M0.json")
    if not base:
        return ["(sem mc_M0.json)"]
    rows = [f"| Tarefa | Variante | n | Acurácia | Δ vs M0 pp [IC95] | McNemar p | piorou/melhorou | Não-inferior (≥ −{margin_pp} pp) |",
            "|---|---|---|---|---|---|---|---|"]
    for f in sorted(out.glob("mc_M*.json")):
        vid = f.stem[3:]
        r = json.loads(f.read_text())
        if "same_binary_as" in r:
            rows.append(f"| todas | {vid} | | = M0 (mesmos pesos) | | | | |")
            continue
        for task, t in r.items():
            if "items" not in t or "items" not in base.get(task, {}):
                continue
            a, b = base[task]["items"], t["items"]
            n = min(len(a), len(b))
            if vid == "M0":
                rows.append(f"| {task} | M0 | {n} | {sum(a[:n]) / n:.4f} | — | — | — | — |")
                continue
            bs = paired_bootstrap([float(x) for x in a[:n]], [float(x) for x in b[:n]])
            mc = mcnemar_exact(a[:n], b[:n])
            ok = "sim" if bs["ci_low"] * 100 >= -margin_pp else "**não**"
            rows.append(f"| {task} | {vid} | {n} | {sum(b[:n]) / n:.4f} | {bs['mean_diff'] * 100:+.2f} "
                        f"[{bs['ci_low'] * 100:+.2f}, {bs['ci_high'] * 100:+.2f}] | {mc['p_value']:.3g} | "
                        f"{mc['worse']}/{mc['better']} | {ok} |")
    return rows


def main(out: Path) -> str:
    pre = json.loads((KIT / "config/preregistration.json").read_text())
    ni = pre["noninferiority"]
    plan = _load(out / "plan.json") or {}
    L = [f"# Resumo da rodada `{out.name}`", "",
         "Gerado por `fws.summary` a partir dos artefatos desta pasta. Nenhum número foi digitado.", ""]
    p = plan.get("plan", {})
    env = plan.get("env", {})
    L += ["## Ambiente", "",
          f"- GPUs: {env.get('gpu_names')} · livre {['%.1f' % g for g in env.get('gpu_free_gib', [])]} GiB",
          f"- llama.cpp: {env.get('llama_version')} · dispositivos {env.get('llama_devices')}",
          f"- modo: **{p.get('mode')}** · VRAM/processo ~{p.get('need_gib', 0):.1f} GiB",
          f"- commit: `{(out / 'git_commit.txt').read_text().strip() if (out / 'git_commit.txt').exists() else '?'}`",
          f"- avisos do preflight: {len(plan.get('warnings', []))}", ""]
    for w in plan.get("warnings", []):
        L.append(f"  - {w}")
    if (out / "determinism.txt").exists():
        L += ["", f"**Determinismo entre GPUs:** {(out / 'determinism.txt').read_text().strip()}"]
    L += ["", "## Perplexidade e divergência KL", "",
          "ΔPPL vem de `Mean ln(PPL(Q)/PPL(base))` do llama.cpp: diferença **pareada por token**, "
          "IC95 normal. Decisão pelo limite superior do IC, não pela média.", ""]
    L += ppl_rows(out, ni["max_ppl_increase_pct"])
    L += ["", "## Múltipla escolha (avaliador nativo do llama.cpp)", ""]
    L += mc_rows(out, ni["max_acc_drop_pp"])
    if (out / "tabela_prompts.md").exists():
        L += ["", "## Prompts do relatório e recuperação contextual", "",
              (out / "tabela_prompts.md").read_text()]
    certs = _load(out / "z3_certificates.json") or []
    if certs:
        L += ["", "## Certificados formais (alcance explícito)", "",
              "| Propriedade | Original | Reparado | Violação existe sse | Só a constante decide? |", "|---|---|---|---|---|"]
        for c in certs:
            L.append(f"| {c['property']} | {c['original']['result']} | {c['patched']['result']} | "
                     f"`{c['violation_exists_iff']}` | {'sim' if c['decided_by_patched_constants_only'] else 'não'} |")
    lm = sorted(out.glob("lm_eval_*/**/results_*.json"))
    if lm:
        L += ["", "## lm-eval (geração)", ""]
        for f in lm:
            r = json.loads(f.read_text()).get("results", {})
            vid = next(p for p in f.parts if p.startswith("lm_eval_"))[8:]
            for task, m in r.items():
                vals = {k: v for k, v in m.items() if isinstance(v, (int, float)) and "stderr" not in k}
                L.append(f"- {vid} · {task}: {vals}")
    if (out / "skipped.txt").exists():
        L += ["", "## Não executado", "", "```", (out / "skipped.txt").read_text().strip(), "```"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    print(main(Path(sys.argv[1])))
