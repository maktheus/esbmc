"""PATCH-04: extrai o chat template do GGUF e gera a versao reparada.

O template fica em config/ como arquivo de texto e e passado ao llama-server
com --chat-template-file. Assim o PATCH-04 aparece como o que de fato e:
uma mudanca de CONFIGURACAO de inferencia, comparavel lado a lado com a
alternativa trivial (M7: original + think:false).
"""
from __future__ import annotations

import difflib
import sys
from pathlib import Path


def read_template(gguf_path: Path) -> str:
    import gguf
    r = gguf.GGUFReader(str(gguf_path))
    f = r.fields.get("tokenizer.chat_template")
    if f is None:
        raise KeyError("GGUF sem tokenizer.chat_template")
    return bytes(f.parts[f.data[0]]).decode("utf-8")


def patch_template(tpl: str, old: str = "default('xhigh')", new: str = "default('none')") -> str:
    n = tpl.count(old)
    if n == 0:
        raise ValueError(f"{old!r} nao encontrado no template")
    return tpl.replace(old, new)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("uso: python -m fws.template MODELO.gguf config/")
    out = Path(sys.argv[2])
    orig = read_template(Path(sys.argv[1]))
    new = patch_template(orig)
    (out / "template_original.jinja").write_text(orig)
    (out / "template_patched.jinja").write_text(new)
    sys.stdout.writelines(difflib.unified_diff(
        orig.splitlines(True), new.splitlines(True), "original", "patched"))
