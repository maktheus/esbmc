"""Aplicacao isolada de patches de pesos em arquivos GGUF (estudo de ablacao).

Cada variante (M0..M9) e uma COPIA do GGUF original com um subconjunto de
patches aplicado. O manifesto registra, para cada elemento alterado, o valor
lido ANTES e o valor relido DEPOIS da escrita, alem do SHA-256 de cada arquivo.
Isso responde ao apontamento de rigor: o que foi alterado deixa de ser
declarado e passa a ser medido no proprio binario.

Restricoes deliberadas:
  * So tensores F32/F16/BF16 sao editados elemento a elemento. Num GGUF
    quantizado (Q4_K, Q8_0...) os pesos ficam em blocos com escala comum;
    trocar um "peso" isolado nao tem significado. Nesses casos o protocolo
    correto e: aplicar o patch no GGUF F16 e quantizar TODAS as variantes com
    o mesmo llama-quantize. Normas (gamma) e ssm_a costumam ser F32 mesmo em
    modelos quantizados, entao PATCH-01 e PATCH-03 normalmente funcionam direto.
  * Template (PATCH-04) e clipagem pre-RMS (parte de PATCH-01) NAO sao pesos.
    Ficam no campo "runtime" da variante e sao aplicados pelo motor de
    inferencia (--chat-template-file, flag do kernel), nunca escondidos aqui.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

EDITABLE = {"F32": np.float32, "F16": np.float16, "BF16": None}


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _bf16_to_f32(raw: np.ndarray) -> np.ndarray:
    return (raw.astype(np.uint32) << 16).view(np.float32)


def _f32_to_bf16(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    # arredondamento round-to-nearest-even, igual ao conversor do llama.cpp
    u = u + (0x7FFF + ((u >> 16) & 1))
    return (u >> 16).astype(np.uint16)


def apply_weight_patches(src: Path, dst: Path, patches: list[dict]) -> list[dict]:
    """Copia src->dst e aplica os patches de peso em dst. Retorna o log medido."""
    import gguf  # dependencia so deste modulo

    shutil.copyfile(src, dst)
    reader = gguf.GGUFReader(str(dst), "r+")
    by_name = {t.name: t for t in reader.tensors}
    log = []
    for p in patches:
        if p.get("kind", "weight") != "weight":
            continue
        t = by_name.get(p["tensor"])
        if t is None:
            raise KeyError(f"{p['id']}: tensor {p['tensor']!r} nao existe no GGUF")
        ttype = gguf.GGMLQuantizationType(t.tensor_type).name
        if ttype not in EDITABLE:
            raise TypeError(
                f"{p['id']}: tensor {p['tensor']} e {ttype}; aplique o patch no "
                "GGUF F16/F32 e quantize todas as variantes do mesmo jeito")
        flat = t.data.reshape(-1)
        for idx, new in zip(p["indices"], p["new_values"]):
            if ttype == "BF16":
                before = float(_bf16_to_f32(flat[idx:idx + 1])[0])
                flat[idx] = _f32_to_bf16(np.array([new]))[0]
                after = float(_bf16_to_f32(flat[idx:idx + 1])[0])
            else:
                before = float(flat[idx])
                flat[idx] = EDITABLE[ttype](new)
                after = float(flat[idx])
            expected = p.get("expected_old")
            log.append({
                "patch": p["id"], "tensor": p["tensor"], "dtype": ttype,
                "index": int(idx), "before": before, "after": after,
                "expected_before": None if expected is None else expected[p["indices"].index(idx)],
            })
    reader.data.flush()
    del reader
    return log


def check_expected(log: list[dict], tol: float = 1e-3) -> list[str]:
    """Divergencias entre o valor esperado (relatorio) e o lido no binario."""
    bad = []
    for e in log:
        exp = e["expected_before"]
        if exp is not None and abs(e["before"] - exp) > tol * max(1.0, abs(exp)):
            bad.append(f"{e['patch']} {e['tensor']}[{e['index']}]: relatorio={exp} binario={e['before']}")
    return bad


def build_variants(base: Path, patches_cfg: Path, variants_cfg: Path, outdir: Path) -> dict:
    patches = {p["id"]: p for p in json.loads(patches_cfg.read_text())["patches"]}
    variants = json.loads(variants_cfg.read_text())["variants"]
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = {"base": {"path": str(base), "sha256": sha256(base)}, "variants": {}}
    for vid, v in variants.items():
        weight_ids = [i for i in v.get("patches", []) if patches[i].get("kind", "weight") == "weight"]
        if not weight_ids:
            path, log = base, []          # M0, M2, M6, M7: mesmo binario do original
        else:
            path = outdir / f"{base.stem}.{vid}.gguf"
            log = apply_weight_patches(base, path, [patches[i] for i in weight_ids])
        manifest["variants"][vid] = {
            "description": v.get("description", ""),
            "gguf": str(path), "sha256": sha256(path),
            "weight_patches": weight_ids,
            "runtime": v.get("runtime", {}),
            "measured_edits": log,
            "mismatches_vs_report": check_expected(log),
        }
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("uso: python -m fws.gguf_patch BASE.gguf patches.json variants.json OUTDIR")
    m = build_variants(*map(Path, sys.argv[1:]))
    for vid, v in m["variants"].items():
        flag = "  !! " + "; ".join(v["mismatches_vs_report"]) if v["mismatches_vs_report"] else ""
        print(f"{vid}: {v['sha256'][:12]} {len(v['measured_edits'])} edicoes{flag}")
