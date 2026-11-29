"""Modelo de ensaio: stories15M (Llama, todos os tensores F32) com os valores
do relatorio plantados, mais um chat template com default('xhigh').

Exercita patches, expected_old, template e PPL/KL exatamente como o modelo
real, em minutos. Nao e o modelo do sanitizer: os numeros de PPL/acuracia
dele nao significam nada; o que se verifica e o ENCANAMENTO.

    python gpu/make_fake_model.py SAIDA_DIR
Gera SAIDA_DIR/fake_orig.gguf e SAIDA_DIR/patches.json.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/ggml-org/models-moved/resolve/main/tinyllamas/stories15M.gguf"
TEMPLATE = (
    "{%- set effort = reasoning_effort | default('xhigh') -%}\n"
    "{%- for m in messages -%}<|{{ m.role }}|>{{ m.content }}\n"
    "{% endfor -%}{%- if add_generation_prompt -%}{%- if effort != 'none' -%}<think>"
    "{%- endif -%}<|assistant|>{%- endif -%}\n")

PATCHES = {"patches": [
    {"id": "P01_GAMMA", "kind": "weight", "of": "PATCH-01", "tensor": "blk.0.attn_norm.weight",
     "indices": [3, 7, 11], "expected_old": [0.0, 0.0, 0.0], "new_values": [0.125, 0.125, 0.125]},
    {"id": "P01_CLIP", "kind": "runtime", "of": "PATCH-01"},
    {"id": "P02_SIGN", "kind": "weight", "of": "PATCH-02", "tensor": "blk.1.attn_q.weight",
     "indices": [5, 9, 13], "expected_old": [-0.281356] * 3, "new_values": [0.281356] * 3},
    # llama nao tem SSM: uma norma faz o papel de ssm_a (so encanamento)
    {"id": "P03_DECAY", "kind": "weight", "of": "PATCH-03", "tensor": "blk.5.attn_norm.weight",
     "indices": [0, 1], "expected_old": [-139.421265] * 2, "new_values": [-20.0, -20.0]},
    {"id": "P04_TEMPLATE", "kind": "runtime", "of": "PATCH-04"},
]}


def main(out: Path, gguf_scripts: Path | None) -> None:
    import gguf
    out.mkdir(parents=True, exist_ok=True)
    src = out / "stories15M.gguf"
    if not src.exists():
        urllib.request.urlretrieve(URL, src)
    tmp = out / "fake_tmp.gguf"
    shutil.copyfile(src, tmp)
    r = gguf.GGUFReader(str(tmp), "r+")
    T = {t.name: t for t in r.tensors}
    for p in PATCHES["patches"]:
        if p["kind"] == "weight":
            T[p["tensor"]].data.reshape(-1)[p["indices"]] = p["expected_old"]
    r.data.flush()
    del r
    script = (gguf_scripts or Path(gguf.__file__).parent / "scripts") / "gguf_new_metadata.py"
    subprocess.run([sys.executable, str(script), "--chat-template", TEMPLATE, str(tmp),
                    str(out / "fake_orig.gguf"), "--force"], check=True, capture_output=True)
    tmp.unlink()
    (out / "patches.json").write_text(json.dumps(PATCHES, indent=1))
    print(out / "fake_orig.gguf")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
