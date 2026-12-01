# -*- coding: utf-8 -*-
"""Gera M1 e M8 localmente a partir do M0.gguf (sem depender da Jabil), com o patcher do kit.

M1 = PATCH-01 (3 pesos nulos -> 0,125). M8 = todos os patches de pesos (8 edicoes). Cada valor e relido do arquivo
antes e depois da escrita e comparado com o certificado (mismatches deve ficar vazio).
Uso: python gera_m1_m8_local.py <M0.gguf> <pasta_saida>
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fws.gguf_patch import apply_weight_patches, check_expected

base, outdir = Path(sys.argv[1]), Path(sys.argv[2])
cfg = Path(__file__).resolve().parents[2] / "config"
patches = {p["id"]: p for p in json.loads((cfg / "patches.qwen38_27b.json").read_text(encoding="utf-8"))["patches"]}
variants = json.loads((cfg / "variants.jabil.json").read_text(encoding="utf-8"))["variants"]
res = {}
for vid in ("M1", "M8"):
    ids = [i for i in variants[vid]["patches"] if patches[i].get("kind", "weight") == "weight"]
    dst = outdir / f"{vid}.gguf"
    log = apply_weight_patches(base, dst, [patches[i] for i in ids])
    res[vid] = {"gguf": str(dst), "edicoes": len(log), "divergencias_vs_certificado": check_expected(log), "log": log}
    print(vid, len(log), "edicoes; divergencias:", check_expected(log) or "nenhuma", flush=True)
(outdir / "manifest_local.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
