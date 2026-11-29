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
KLD_RE = re.compile(r"Mean\s+KLD:\s*([\d.eE+-]+)\s*±\s*([\d.eE+-]+)")
SAME_TOP_RE = re.compile(r"Same top p:\s*([\d.]+)\s*±\s*([\d.]+)\s*%")


def parse(log: str) -> dict:
    out = {}
    if m := PPL_RE.search(log):
        out["ppl"], out["ppl_stderr"] = float(m[1]), float(m[2])
    if m := KLD_RE.search(log):
        out["kld_mean"], out["kld_stderr"] = float(m[1]), float(m[2])
    if m := SAME_TOP_RE.search(log):
        out["same_top_pct"], out["same_top_stderr"] = float(m[1]), float(m[2])
    return out


def run(binary: str, gguf: str, text: Path, ctx: int, extra: list[str], log_path: Path) -> dict:
    cmd = [binary, "-m", gguf, "-f", str(text), "-c", str(ctx), *extra]
    p = subprocess.run(cmd, capture_output=True, text=True)
    log_path.write_text(p.stdout + p.stderr)
    res = parse(p.stdout + p.stderr)
    res.update({"cmd": cmd, "returncode": p.returncode})
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--text", type=Path, required=True, help="wiki.test.raw ou amostra C4")
    ap.add_argument("--dataset", default="wikitext2")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--binary", default="llama-perplexity")
    ap.add_argument("--extra", default="-ngl 99", help="args extras iguais p/ todas")
    ap.add_argument("--outdir", type=Path, default=Path("results"))
    a = ap.parse_args()

    man = json.loads(a.manifest.read_text())["variants"]
    a.outdir.mkdir(parents=True, exist_ok=True)
    base_kld = a.outdir / f"{a.dataset}.M0.kld"
    extra = a.extra.split()
    results = {}
    # M0 primeiro: produz os logits de referencia
    results["M0"] = run(a.binary, man["M0"]["gguf"], a.text, a.ctx,
                        extra + ["--kl-divergence-base", str(base_kld)],
                        a.outdir / f"ppl_{a.dataset}_M0.log")
    seen = {man["M0"]["sha256"]}
    for vid, v in man.items():
        if vid == "M0":
            continue
        if v["sha256"] in seen and not v["runtime"]:
            results[vid] = {"same_binary_as": "M0"}   # sem mudanca de peso: PPL identica
            continue
        rt = v["runtime"]
        rt_args = rt.get("llama_args", "").split()
        results[vid] = run(a.binary, v["gguf"], a.text, a.ctx,
                           extra + rt_args + ["--kl-divergence-base", str(base_kld), "--kl-divergence"],
                           a.outdir / f"ppl_{a.dataset}_{vid}.log")
    (a.outdir / f"ppl_{a.dataset}.json").write_text(json.dumps(results, indent=2))
    for vid, r in results.items():
        print(vid, {k: r.get(k) for k in ("ppl", "ppl_stderr", "kld_mean", "same_top_pct", "same_binary_as")})


if __name__ == "__main__":
    main()
