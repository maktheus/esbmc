"""Perplexidade e divergencia KL por variante via llama-perplexity.

KL e mais sensivel que PPL: duas variantes podem ter a mesma PPL media e
distribuicoes de proximo token muito diferentes. Fluxo do llama.cpp:
  1. M0 grava os logits base:  --kl-divergence-base base.kld
  2. cada variante compara:    --kl-divergence-base base.kld --kl-divergence
Mesmo texto, mesmo -c, mesmo -b, mesma quantizacao em todas as variantes.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)")
# Formato medido no llama.cpp b12800 (modo --kl-divergence NAO imprime "Final estimate")
NUM = r"([-\d.eE+]+)\s*±\s*([-\d.eE+]+)"
KL_FIELDS = {
    "ppl_q": rf"Mean PPL\(Q\)\s*:\s*{NUM}",
    "ppl_base": rf"Mean PPL\(base\)\s*:\s*{NUM}",
    "ln_ppl_ratio": rf"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*{NUM}",
    "kld_mean": rf"Mean\s+KLD:\s*{NUM}",
    "rms_dp_pct": rf"RMS Δp\s*:\s*{NUM}\s*%",
    "same_top_pct": rf"Same top p:\s*{NUM}\s*%",
}
KL_SINGLE = {"kld_max": r"Maximum KLD:\s*([-\d.eE+]+)", "kld_p99": r"99\.0%\s+KLD:\s*([-\d.eE+]+)"}


def parse(log: str) -> dict:
    out = {}
    if m := PPL_RE.search(log):
        out["ppl"], out["ppl_stderr"] = float(m[1]), float(m[2])
    for k, rx in KL_FIELDS.items():
        if m := re.search(rx, log):
            out[k], out[k + "_stderr"] = float(m[1]), float(m[2])
    for k, rx in KL_SINGLE.items():
        if m := re.search(rx, log):
            out[k] = float(m[1])
    if "ln_ppl_ratio" in out:
        # diferenca PAREADA por token; IC95 normal sobre ln(PPL_Q/PPL_base)
        import math
        mu, se = out["ln_ppl_ratio"], out["ln_ppl_ratio_stderr"]
        out["ppl"] = out.get("ppl", out.get("ppl_q"))
        out["delta_ppl_pct"] = (math.exp(mu) - 1) * 100
        out["delta_ppl_pct_ci95"] = [(math.exp(mu - 1.96 * se) - 1) * 100,
                                     (math.exp(mu + 1.96 * se) - 1) * 100]
    return out


def run(binary: str, gguf: str, text: Path, ctx: int, extra: list[str], log_path: Path) -> dict:
    cmd = [binary, "-m", gguf, "-f", str(text), "-c", str(ctx), *extra]
    p = subprocess.run(cmd, capture_output=True, text=True)
    log_path.write_text(p.stdout + p.stderr)
    res = parse(p.stdout + p.stderr)
    res.update({"cmd": cmd, "returncode": p.returncode})
    return res


def main() -> None:
    """Roda UMA lista de variantes num processo (um worker = uma GPU).

    O agendador (run_campaign.sh) chama primeiro `--variants M0 --make-base`
    e depois um worker por GPU com o resto das variantes, todos lendo o
    mesmo arquivo de logits base.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--text", type=Path, required=True, help="wiki.test.raw ou amostra C4")
    ap.add_argument("--dataset", default="wikitext2")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--chunks", type=int, default=None, help="limita chunks (tamanho do .kld)")
    ap.add_argument("--binary", default="llama-perplexity")
    ap.add_argument("--extra", default="-ngl 99", help="args extras iguais p/ todas")
    ap.add_argument("--variants", default=None, help="lista M1,M4,... (padrao: todas)")
    ap.add_argument("--make-base", action="store_true", help="grava logits base (so M0)")
    ap.add_argument("--tag", default="", help="sufixo do log, ex.: gpu0")
    ap.add_argument("--outdir", type=Path, default=Path("results"))
    a = ap.parse_args()

    man = json.loads(a.manifest.read_text())["variants"]
    a.outdir.mkdir(parents=True, exist_ok=True)
    base_kld = a.outdir / f"{a.dataset}.M0.kld"
    extra = a.extra.split() + (["--chunks", str(a.chunks)] if a.chunks else [])
    wanted = a.variants.split(",") if a.variants else list(man)
    results = {}
    for vid in wanted:
        v = man[vid]
        log = a.outdir / f"ppl_{a.dataset}_{vid}{('_' + a.tag) if a.tag else ''}.log"
        if a.make_base:
            results[vid] = run(a.binary, v["gguf"], a.text, a.ctx,
                               extra + ["--kl-divergence-base", str(base_kld)], log)
            continue
        if v["sha256"] == man["M0"]["sha256"] and not v["runtime"].get("requires_engine_patch"):
            # mesmos pesos, mesmo kernel: PPL identica por definicao (template e
            # think:false nao mudam o texto cru avaliado). Registrado, nao rodado.
            results[vid] = {"same_binary_as": "M0"}
            continue
        if v["runtime"].get("requires_engine_patch"):
            results[vid] = {"skipped": "requires_engine_patch"}
            continue
        if not base_kld.exists():
            raise SystemExit(f"{base_kld} nao existe: rode antes --variants M0 --make-base")
        results[vid] = run(a.binary, v["gguf"], a.text, a.ctx,
                           extra + ["--kl-divergence-base", str(base_kld), "--kl-divergence"], log)
    name = f"ppl_{a.dataset}{('_' + a.tag) if a.tag else ''}.json"
    (a.outdir / name).write_text(json.dumps(results, indent=2))
    for vid, r in results.items():
        print(vid, {k: r.get(k) for k in ("ppl", "delta_ppl_pct", "delta_ppl_pct_ci95", "kld_mean", "same_top_pct",
                                          "same_binary_as", "skipped", "returncode")})


if __name__ == "__main__":
    main()
