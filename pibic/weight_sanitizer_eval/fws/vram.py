"""Plano de execucao para N GPUs a partir dos metadados do GGUF.

Decide entre dois modos:
  * parallel -- o modelo cabe numa GPU: cada GPU roda uma variante diferente
                ao mesmo tempo (CUDA_VISIBLE_DEVICES=i). Throughput ~N vezes.
  * split    -- nao cabe: uma variante por vez, camadas divididas entre as
                GPUs (--split-mode layer --tensor-split 1,1). Sem NVLink, o
                split por camada e o unico que nao paga trafego PCIe por token.
Tambem estima o arquivo de logits do --kl-divergence-base, que guarda o
vocabulario inteiro por token avaliado e facilmente passa de dezenas de GB.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

GiB = 1024 ** 3
CUDA_OVERHEAD = 0.9 * GiB      # contexto CUDA + cuBLAS por processo
COMPUTE_FLOOR = 0.5 * GiB      # buffers de computacao alem dos logits


def _field(r, key, default=None):
    f = r.fields.get(key)
    if f is None:
        return default
    v = f.parts[f.data[0]]
    try:
        return v.tolist()[0] if hasattr(v, "tolist") and len(v) == 1 else bytes(v).decode()
    except (TypeError, ValueError, UnicodeDecodeError):
        return default


def model_info(path: Path) -> dict:
    import gguf
    r = gguf.GGUFReader(str(path))
    arch = _field(r, "general.architecture", "llama")
    n_embd = _field(r, f"{arch}.embedding_length")
    n_head = _field(r, f"{arch}.attention.head_count") or 1
    if isinstance(n_head, list):           # alguns modelos guardam por camada
        n_head = max(n_head)
    n_kv = _field(r, f"{arch}.attention.head_count_kv", n_head)
    if isinstance(n_kv, list):
        n_kv = max(n_kv)
    head_dim = _field(r, f"{arch}.attention.key_length") or (n_embd // n_head if n_embd else 128)
    tok = r.fields.get("tokenizer.ggml.tokens")
    n_vocab = len(tok.data) if tok is not None else 32000
    from collections import Counter
    dtypes = Counter(gguf.GGMLQuantizationType(t.tensor_type).name for t in r.tensors)
    return {"arch": arch, "file_bytes": path.stat().st_size,
            "n_ctx_train": _field(r, f"{arch}.context_length"),
            "n_layer": _field(r, f"{arch}.block_count"), "n_embd": n_embd,
            "n_head_kv": n_kv, "head_dim": head_dim, "n_vocab": n_vocab,
            "has_chat_template": "tokenizer.chat_template" in r.fields,
            "dtypes": dict(dtypes)}


def vram_need(info: dict, ctx: int, ubatch: int = 512, parallel_slots: int = 1) -> int:
    """Bytes por processo. Conservador: KV em f16 para TODAS as camadas
    (em modelos hibridos SSM so parte delas tem KV, entao superestima)."""
    kv = 2 * info["n_layer"] * ctx * parallel_slots * info["n_head_kv"] * info["head_dim"] * 2
    logits = ubatch * info["n_vocab"] * 4
    return int(info["file_bytes"] * 1.02 + kv + logits + COMPUTE_FLOOR + CUDA_OVERHEAD)


def kld_base_bytes(info: dict, n_tokens: int, ctx: int, chunks: int | None = None) -> int:
    """llama-perplexity pontua ctx - 1 - ctx/2 tokens por chunk e grava, por
    token, n_vocab log-probs em uint16 + 2 floats. Conferido no b12800:
    6 chunks, ctx 128, vocab 32000 -> previsto 24 195 024 B, medido 24 198 116 B
    (diferenca = cabecalho)."""
    n_chunks = n_tokens // ctx if chunks is None else min(chunks, n_tokens // ctx)
    return n_chunks * (ctx - 1 - ctx // 2) * (info["n_vocab"] * 2 + 8)


def plan(info: dict, gpus_free: list[int], ctx: int, margin: float = 0.92) -> dict:
    need = vram_need(info, ctx)
    usable = [int(g * margin) for g in gpus_free]
    if usable and all(need <= u for u in usable):
        mode = "parallel"
    elif sum(usable) >= need + CUDA_OVERHEAD * (len(usable) - 1):
        mode = "split"
    else:
        mode = "does_not_fit"
    return {"mode": mode, "need_gib": need / GiB, "usable_gib": [u / GiB for u in usable],
            "workers": len(usable) if mode == "parallel" else (1 if mode == "split" else 0),
            "llama_gpu_args": (["--split-mode", "layer", "--tensor-split", ",".join(["1"] * len(usable))]
                               if mode == "split" else [])}


def nvidia_free_bytes() -> list[int]:
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []
    return [int(x) * 1024 ** 2 for x in out.split()]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("uso: python -m fws.vram MODELO.gguf [ctx] [n_tokens_texto]")
    info = model_info(Path(sys.argv[1]))
    ctx = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    free = nvidia_free_bytes() or [int(os.environ.get("FWS_FAKE_GPU_GIB", "16")) * GiB] * 2
    p = plan(info, free, ctx)
    if len(sys.argv) > 3:
        p["kld_base_gib_full"] = kld_base_bytes(info, int(sys.argv[3]), ctx) / GiB
    print(json.dumps({"model": info, "plan": p}, indent=2))
