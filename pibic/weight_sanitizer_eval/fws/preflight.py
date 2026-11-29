"""Checagem antes da campanha: falha cedo, nao depois de horas de GPU.

    python -m fws.preflight MODELO.gguf [--ctx 2048] [--out results/plan.json]

Codigo de saida 0 = pode rodar; 1 = ha bloqueio (listado). Avisos nao bloqueiam,
mas ficam no plan.json e devem ser citados no relatorio se nao forem resolvidos.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from . import vram

KIT = Path(__file__).resolve().parents[1]
GiB = vram.GiB


def _run(cmd: list[str]) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return p.stdout + p.stderr
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        return f"ERRO: {e}"


def check_binaries(errors, warns, info):
    for b in ("llama-server", "llama-perplexity"):
        if not shutil.which(b):
            errors.append(f"{b} nao esta no PATH (rode gpu/setup_gpu.sh e `source env.sh`)")
    if shutil.which("llama-server"):
        info["llama_version"] = _run(["llama-server", "--version"]).strip().splitlines()[-1:]
        devs = _run(["llama-server", "--list-devices"])
        info["llama_devices"] = [l.strip() for l in devs.splitlines() if "CUDA" in l]
        if len(info["llama_devices"]) < 2:
            warns.append(f"llama.cpp ve {len(info['llama_devices'])} GPU(s) CUDA; esperado 2 "
                         "(binario compilado sem -DGGML_CUDA=ON?)")


def check_gpus(errors, warns, info, expected: int):
    free = vram.nvidia_free_bytes()
    info["gpu_free_gib"] = [f / GiB for f in free]
    if not free:
        errors.append("nvidia-smi indisponivel: nenhuma GPU detectada")
    elif len(free) < expected:
        warns.append(f"{len(free)} GPU(s) visiveis, esperado {expected}")
    names = _run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]).strip().splitlines()
    info["gpu_names"] = names
    if len(set(names)) > 1:
        warns.append(f"GPUs diferentes {set(names)}: variantes em GPUs distintas podem "
                     "nao ser bit-comparaveis; o teste de determinismo vai dizer")
    return free


def check_patches(errors, warns, info, model: Path, patches_cfg: Path):
    if not patches_cfg.exists():
        errors.append(f"{patches_cfg} nao existe: copie de patches.example.json e preencha")
        return
    import gguf
    import numpy as np
    r = gguf.GGUFReader(str(model))
    tensors = {t.name: t for t in r.tensors}
    for p in json.loads(patches_cfg.read_text())["patches"]:
        if p.get("kind", "weight") != "weight":
            continue
        name = p["tensor"]
        if ".N." in name or name not in tensors:
            errors.append(f"{p['id']}: tensor {name!r} nao existe no modelo"
                          + (" (marcador nao preenchido)" if ".N." in name else ""))
            continue
        t = tensors[name]
        ttype = gguf.GGMLQuantizationType(t.tensor_type).name
        if ttype not in ("F32", "F16", "BF16"):
            errors.append(f"{p['id']}: {name} e {ttype}; patch no F16 e quantize depois")
            continue
        n = int(np.prod([int(s) for s in t.shape]))
        bad = [i for i in p["indices"] if not 0 <= i < n]
        if bad:
            errors.append(f"{p['id']}: indices fora de [0,{n}): {bad}")
            continue
        flat = t.data.reshape(-1)
        if ttype == "BF16":
            from .gguf_patch import _bf16_to_f32
            cur = [float(_bf16_to_f32(flat[i:i + 1])[0]) for i in p["indices"]]
        else:
            cur = [float(flat[i]) for i in p["indices"]]
        exp = p.get("expected_old")
        if exp and any(abs(c - e) > 1e-3 * max(1, abs(e)) for c, e in zip(cur, exp)):
            errors.append(f"{p['id']}: binario tem {cur}, relatorio diz {exp} -- "
                          "indice errado ou modelo diferente do relatorio")
        if len(set(p["indices"])) != len(p["indices"]):
            warns.append(f"{p['id']}: indices repetidos {p['indices']} (marcador?)")
    info["chat_template_has_xhigh"] = False
    info["template_vars"] = []
    f = r.fields.get("tokenizer.chat_template")
    if f is not None:
        tpl = bytes(f.parts[f.data[0]]).decode()
        info["chat_template_has_xhigh"] = "default('xhigh')" in tpl
        info["template_vars"] = [v for v in ("reasoning_effort", "enable_thinking", "thinking",
                                             "reasoning", "think") if v in tpl]
        vs = json.loads((KIT / "config/variants.json").read_text())["variants"]
        kw = vs.get("M7", {}).get("runtime", {}).get("template_kwargs", {})
        if kw and not any(k in tpl for k in kw):
            errors.append(f"M7 passa {list(kw)} mas o template le {info['template_vars']}: "
                          "M7 rodaria COM raciocinio. Ajuste config/variants.json")
    if not info["chat_template_has_xhigh"]:
        warns.append("template do modelo nao contem default('xhigh'): PATCH-04 (M6/M9) nao se aplica")


def check_text(warns):
    for p in (KIT / "prompts").glob("*.jsonl"):
        n = sum('"_SUBSTITUIR"' in l for l in p.read_text().splitlines())
        if n:
            warns.append(f"{p.name}: {n} prompt(s) ainda com _SUBSTITUIR (texto do relatorio)")
    st = _run(["git", "-C", str(KIT), "status", "--porcelain", "config/preregistration.json"])
    if st.strip() and not st.startswith("ERRO"):
        warns.append("config/preregistration.json tem mudancas nao commitadas: "
                     "commite ANTES de ver resultados")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--server-ctx", type=int, default=16384, help="-c do llama-server (prompts)")
    ap.add_argument("--needle-lengths", default="4,16,64,256")
    ap.add_argument("--patches", type=Path, default=KIT / "config/patches.json")
    ap.add_argument("--variants", type=Path, default=KIT / "config/variants.json")
    ap.add_argument("--text", type=Path, default=None, help="wiki.test.raw (estima .kld)")
    ap.add_argument("--chunks", type=int, default=None)
    ap.add_argument("--outdir", type=Path, default=KIT / "results")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--allow-cpu", action="store_true", help="ensaio sem GPU (CI/teste)")
    a = ap.parse_args()

    errors, warns, info = [], [], {}
    if not a.model.exists():
        sys.exit(f"modelo nao encontrado: {a.model}")
    check_binaries(errors, warns, info)
    free = [] if a.allow_cpu else check_gpus(errors, warns, info, a.gpus)
    if a.allow_cpu:
        free = [16 * GiB] * a.gpus
        warns.append("--allow-cpu: GPUs simuladas (16 GiB); plano NAO vale para a maquina real")
    mi = vram.model_info(a.model)
    info["model"] = mi
    plan = vram.plan(mi, free, max(a.ctx, a.server_ctx))
    from .needle import max_tokens
    need_tok = max_tokens([int(x) for x in a.needle_lengths.split(",")])
    plan["server_ctx"], plan["needle_max_tokens"] = a.server_ctx, need_tok
    if need_tok > a.server_ctx:
        errors.append(f"needle mais longo ~{need_tok} tokens > contexto do servidor {a.server_ctx}: "
                      "todo caso longo viraria HTTP 400. Reduza FWS_NEEDLE_LENGTHS ou aumente FWS_SERVER_CTX")
    if mi.get("n_ctx_train") and a.server_ctx > mi["n_ctx_train"]:
        warns.append(f"FWS_SERVER_CTX={a.server_ctx} > contexto de treino {mi['n_ctx_train']}: "
                     "o llama-server limita ao de treino; casos longos podem falhar")
    if plan["mode"] == "does_not_fit":
        errors.append(f"modelo precisa ~{plan['need_gib']:.1f} GiB; GPUs somam "
                      f"{sum(plan['usable_gib']):.1f} GiB uteis. Use quantizacao menor ou ctx menor")
    check_patches(errors, warns, info, a.model, a.patches)
    check_text(warns)

    # disco: variantes com pesos alterados + logits do KL
    vs = json.loads(a.variants.read_text())["variants"]
    kinds = ({p["id"]: p.get("kind", "weight") for p in json.loads(a.patches.read_text())["patches"]}
             if a.patches.exists() else {})
    n_weight_variants = sum(1 for v in vs.values()
                            if any(kinds.get(p, "weight") == "weight" for p in v.get("patches", [])))
    need_disk = n_weight_variants * mi["file_bytes"]
    if a.text and a.text.exists():
        n_tok = a.text.stat().st_size // 4          # ~4 bytes/token em ingles
        plan["kld_base_gib"] = vram.kld_base_bytes(mi, n_tok, a.ctx, a.chunks) / GiB
        need_disk += plan["kld_base_gib"] * GiB
        if plan["kld_base_gib"] > 20 and not a.chunks:
            warns.append(f".kld base ~{plan['kld_base_gib']:.0f} GiB; considere --chunks "
                         "(e registre o valor na pre-registracao)")
    a.outdir.mkdir(parents=True, exist_ok=True)
    free_disk = shutil.disk_usage(a.outdir).free
    plan["disk_need_gib"], plan["disk_free_gib"] = need_disk / GiB, free_disk / GiB
    if need_disk > free_disk * 0.9:
        errors.append(f"disco: precisa ~{need_disk / GiB:.1f} GiB, livre {free_disk / GiB:.1f} GiB")

    report = {"ok": not errors, "errors": errors, "warnings": warns, "plan": plan, "env": info}
    out = a.out or a.outdir / "plan.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"modo: {plan['mode']}  workers: {plan['workers']}  "
          f"VRAM/processo: {plan['need_gib']:.1f} GiB  disco: {plan['disk_need_gib']:.1f}/{plan['disk_free_gib']:.0f} GiB")
    for w in warns:
        print("  aviso:", w)
    for e in errors:
        print("  BLOQUEIO:", e)
    print(f"plano em {out}")
    sys.exit(0 if not errors else 1)


if __name__ == "__main__":
    main()
