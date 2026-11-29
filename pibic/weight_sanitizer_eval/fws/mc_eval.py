"""Multipla escolha (HellaSwag, Winogrande, MMLU) pelo avaliador NATIVO do llama.cpp.

Por que nao lm-eval aqui: o lm-eval calcula loglikelihood via /v1/completions
com echo=True e corta os logprobs em ctxlen, que depende de tokenizar o
contexto. Contra o llama-server (sem /tokenizer_info) o backend cai em
tokenizer=None e ctxlen=1 -- a acuracia sairia da fatia errada, em silencio.
O llama-perplexity usa o mesmo binario e kernel da PPL, e sorteia os itens
com semente fixa (std::mt19937 rng(1), perplexity.cpp no b12800): os mesmos
itens, na mesma ordem, em todas as variantes. O pareamento do McNemar vale.

A saida nativa imprime a acuracia ACUMULADA apos cada item; a diferenca
entre linhas consecutivas recupera o acerto de cada item.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

TASKS = {
    "hellaswag": {"flag": ["--hellaswag", "--hellaswag-tasks"], "file_arg": "-f"},
    "winogrande": {"flag": ["--winogrande", "--winogrande-tasks"], "file_arg": "-f"},
    "mmlu": {"flag": ["--multiple-choice", "--multiple-choice-tasks"], "file_arg": "-bf"},
}
ROW = re.compile(r"^(\d+)\s+([\d.]+)%?(?:\s|$)", re.M)
FINAL = re.compile(r"Final (?:result|Winogrande score)[^:]*:\s*([\d.]+)\s*\+/-\s*([\d.]+)")


def per_item(log: str) -> list[bool]:
    rows = [(int(i), float(a)) for i, a in ROW.findall(log)]
    # remove repeticoes/ruido: so a sequencia 1..n crescente
    seq, expect = [], 1
    for i, acc in rows:
        if i == expect:
            seq.append(acc)
            expect += 1
    correct, prev = [], 0
    for n, acc in enumerate(seq, 1):
        hits = round(acc * n / 100)
        correct.append(hits - prev == 1)
        prev = hits
    return correct


def run_task(binary: str, gguf: str, task: str, data: Path, n_tasks: int, ctx: int,
             extra: list[str], log_path: Path) -> dict:
    t = TASKS[task]
    cmd = [binary, "-m", gguf, t["file_arg"], str(data), t["flag"][0], t["flag"][1], str(n_tasks),
           "-c", str(ctx), *extra]
    p = subprocess.run(cmd, capture_output=True, text=True)
    log = p.stdout + p.stderr
    log_path.write_text(log)
    items = per_item(log)
    m = FINAL.search(log)
    return {"task": task, "cmd": cmd, "returncode": p.returncode, "n": len(items),
            "acc": (sum(items) / len(items)) if items else None,
            "final_reported": float(m[1]) if m else None,
            "final_stderr": float(m[2]) if m else None, "items": items}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--variants", required=True, help="M0,M1,...")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--tasks", default="hellaswag,winogrande,mmlu")
    ap.add_argument("--n", type=int, default=2000, help="itens por tarefa (pre-registrar)")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--binary", default="llama-perplexity")
    ap.add_argument("--extra", default="-ngl 99")
    ap.add_argument("--outdir", type=Path, default=Path("results"))
    a = ap.parse_args()

    files = {"hellaswag": "hellaswag_val_full.txt", "winogrande": "winogrande-debiased-eval.csv",
             "mmlu": "mmlu-validation.bin"}
    man = json.loads(a.manifest.read_text())["variants"]
    for vid in a.variants.split(","):
        v = man[vid]
        if v["runtime"].get("requires_engine_patch"):
            continue
        if vid != "M0" and v["sha256"] == man["M0"]["sha256"]:
            # template/think nao mudam o score de multipla escolha (texto cru)
            (a.outdir / f"mc_{vid}.json").write_text(json.dumps({"same_binary_as": "M0"}))
            continue
        res = {}
        for task in a.tasks.split(","):
            data = a.data_dir / files[task]
            if not data.exists():
                res[task] = {"skipped": f"{data} ausente"}
                continue
            res[task] = run_task(a.binary, v["gguf"], task, data, a.n, a.ctx, a.extra.split(),
                                 a.outdir / f"mc_{task}_{vid}.log")
            r = res[task]
            print(f"{vid} {task}: n={r['n']} acc={r['acc']} (relatado {r['final_reported']})")
        (a.outdir / f"mc_{vid}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
