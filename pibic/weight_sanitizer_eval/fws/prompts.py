"""Executa a suite de prompts contra um servidor e grava TUDO em JSONL.

Responde a "mostre as respostas reais do modelo antes e depois": nenhum numero
do relatorio deve vir de outro lugar que nao este log.

Backends (so urllib, sem dependencias):
  * openai  -- llama-server (/v1/chat/completions). Inicie um servidor por
               variante: llama-server -m VARIANTE.gguf [--chat-template-file T]
  * ollama  -- /api/chat, aceita "think": false (grupo M7)

Uso:
  python -m fws.prompts --variant M0 --backend openai --url http://127.0.0.1:8080 \
      --suite prompts/suite.jsonl --budgets 16,32,64,128,256,512 --repeats 5 \
      --out results/prompts_M0.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path


def evaluate(case: dict, text: str) -> bool:
    kind, exp = case["eval"]["kind"], case["eval"].get("expected")
    t = (text or "").strip()
    if kind == "exact":
        return t.upper().rstrip(".") == str(exp).upper()
    if kind == "startswith":
        return t.upper().startswith(str(exp).upper())
    if kind == "contains":
        return str(exp).lower() in t.lower()
    if kind == "regex":
        return re.search(exp, t, re.S) is not None
    if kind == "json_valid":
        m = re.search(r"\{.*\}|\[.*\]", t, re.S)
        if not m:
            return False
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return False
        return all(k in obj for k in case["eval"].get("required_keys", [])) if isinstance(obj, dict) else True
    if kind == "nonempty":
        return len(t) > 0
    raise ValueError(f"avaliador desconhecido: {kind}")


def _post(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def call(backend: str, url: str, messages: list, budget: int, gen: dict,
         think: bool | None, timeout: float, template_kwargs: dict | None = None) -> dict:
    t0 = time.perf_counter()
    if backend == "openai":
        body = {"messages": messages, "max_tokens": budget, **gen}
        if template_kwargs:
            # Medido no b12800: enable_thinking=false NAO desliga o raciocinio
            # num template que le reasoning_effort. Passe a variavel que o
            # template realmente le (o preflight a detecta).
            body["chat_template_kwargs"] = template_kwargs
        r = _post(url.rstrip("/") + "/v1/chat/completions", body, timeout)
        msg = r["choices"][0]["message"]
        usage = r.get("usage", {})
        out = {"content": msg.get("content") or "",
               "reasoning": msg.get("reasoning_content") or "",
               "finish_reason": r["choices"][0].get("finish_reason"),
               "completion_tokens": usage.get("completion_tokens"),
               "prompt_tokens": usage.get("prompt_tokens")}
    elif backend == "ollama":
        body = {"model": gen.pop("model"), "messages": messages, "stream": False,
                "options": {"num_predict": budget, **gen}}
        if think is not None:
            body["think"] = think
        r = _post(url.rstrip("/") + "/api/chat", body, timeout)
        out = {"content": r["message"].get("content", ""),
               "reasoning": r["message"].get("thinking", ""),
               "finish_reason": r.get("done_reason"),
               "completion_tokens": r.get("eval_count"),
               "prompt_tokens": r.get("prompt_eval_count")}
    else:
        raise ValueError(backend)
    out["latency_s"] = time.perf_counter() - t0
    out["raw"] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--backend", choices=["openai", "ollama"], default="openai")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default=None, help="nome do modelo (ollama)")
    ap.add_argument("--suite", type=Path, required=True)
    ap.add_argument("--budgets", default="512")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--think", choices=["true", "false"], default=None)
    ap.add_argument("--template-kwargs", default=None,
                    help='JSON p/ llama-server, ex.: \'{"reasoning_effort": "none"}\'')
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    cases = [json.loads(l) for l in a.suite.read_text().splitlines() if l.strip()]
    think = None if a.think is None else a.think == "true"
    tkw = json.loads(a.template_kwargs) if a.template_kwargs else None
    if a.backend == "openai" and think is not None and not tkw:
        raise SystemExit("--think so vale no Ollama; no llama-server use --template-kwargs "
                         "com a variavel que o template le (veja plan.json: template_vars)")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("a") as f:
        for budget in map(int, a.budgets.split(",")):
            for case in cases:
                for rep in range(a.repeats):
                    gen = {"temperature": a.temperature, "seed": a.seed + rep}
                    if a.backend == "ollama":
                        gen["model"] = a.model
                    try:
                        r = call(a.backend, a.url, case["messages"], budget, dict(gen), think, a.timeout, tkw)
                        err = None
                    except Exception as e:  # registra a falha, nao a esconde
                        r, err = {"content": "", "reasoning": "", "raw": None}, repr(e)
                    rec = {"variant": a.variant, "case": case["id"], "budget": budget,
                           "repeat": rep, "generation": {**gen, "think": think, "template_kwargs": tkw},
                           "messages": case["messages"], **r, "error": err,
                           "visible_chars": len(r["content"]), "empty": not r["content"].strip(),
                           "correct": False if err else evaluate(case, r["content"])}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(f"{a.variant} b={budget} {case['id']} rep={rep} "
                          f"ok={rec['correct']} vazio={rec['empty']} err={err}")


if __name__ == "__main__":
    main()
