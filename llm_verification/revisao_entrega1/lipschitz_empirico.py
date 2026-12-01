# -*- coding: utf-8 -*-
"""Revisão da Entrega I, apontamento de rigor.

Mede, com os pesos reais do GGUF e estados ocultos reais (não sintéticos), a
amplificação de perturbações no Qwen2.5-7B (ou em qualquer GGUF qwen2), e a
compara com o G_total declarado na Entrega I.

Cada razão ||f(h+d) - f(h)|| / ||d|| medida é um LIMITE INFERIOR da constante de
Lipschitz local de f em h. Se o limite inferior medido passa do G_total
declarado, o G_total não é uma cota superior (não é uma cota de Lipschitz).

Uso:
  python lipschitz_empirico.py <arquivo.gguf> <saida.json> [--tag nome]
"""
import json, sys, time, urllib.request, argparse
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

PROMPT = ("Tank T1 level sensor reads 97%. The safety limit is 95%. "
          "Reply with exactly one word, OPEN or HOLD, for the drain valve command.")

def ollama_tokens(model, prompt):
    req = urllib.request.Request("http://localhost:11434/api/generate", method="POST",
        data=json.dumps({"model": model, "prompt": prompt, "stream": False,
                         "options": {"temperature": 0, "num_predict": 1, "seed": 0}}).encode(),
        headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=600).read())
    ctx, ec = r["context"], r["eval_count"]   # contexto = template + prompt + gerados
    return ctx[:-ec], ctx[-ec], r.get("response", "")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf"); ap.add_argument("out"); ap.add_argument("--ollama", default="qwen2.5:7b")
    ap.add_argument("--dirs", type=int, default=8); ap.add_argument("--rel", type=float, default=1e-3)
    a = ap.parse_args()
    t0 = time.time()
    R = GGUFReader(a.gguf)
    F = {k: f.parts[-1][0] for k, f in R.fields.items() if k.startswith("qwen2.")}
    T = {t.name: t for t in R.tensors}
    L, d = int(F["qwen2.block_count"]), int(F["qwen2.embedding_length"])
    nh, nkv = int(F["qwen2.attention.head_count"]), int(F["qwen2.attention.head_count_kv"])
    hd, theta, eps = d // nh, float(F["qwen2.rope.freq_base"]), float(F["qwen2.attention.layer_norm_rms_epsilon"])
    W = lambda n: dequantize(T[n].data, T[n].tensor_type).astype(np.float64)
    def rows(n, ids):
        t = T[n]; return dequantize(t.data[ids], t.tensor_type).astype(np.float64)

    toks, next_ollama, resp = ollama_tokens(a.ollama, PROMPT)
    n = len(toks)
    print(f"{n} tokens no prompt; ollama prevê token {next_ollama} ({resp!r})")

    rng = np.random.default_rng(0)
    h0 = rows("token_embd.weight", np.array(toks))            # (n, d) estado real
    # lote: [0]=nominal, [1..D]=perturbação na entrada (ponta a ponta)
    D = a.dirs
    dirs = rng.standard_normal((D, n, d))
    dirs /= np.linalg.norm(dirs.reshape(D, -1), axis=1)[:, None, None]
    scale = a.rel * np.linalg.norm(h0)
    H = np.concatenate([h0[None], h0[None] + scale * dirs], 0)  # (1+D, n, d)
    din = scale

    pos = np.arange(n)
    inv = theta ** (-np.arange(0, hd, 2) / hd)
    ang = pos[:, None] * inv[None]
    cos, sin = np.cos(ang), np.sin(ang)
    def rope(x):  # x (..., n, heads, hd), NEOX
        x1, x2 = x[..., : hd // 2], x[..., hd // 2:]
        c, s = cos[:, None, :], sin[:, None, :]
        return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], -1)
    def rms(x, g): return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * g
    mask = np.triu(np.full((n, n), -np.inf), 1)
    silu = lambda z: z / (1 + np.exp(-z))

    def block(X, P):
        B = X.shape[0]
        x = rms(X, P["an"])
        q = (x @ P["q"].T + P["qb"]).reshape(B, n, nh, hd)
        k = (x @ P["k"].T + P["kb"]).reshape(B, n, nkv, hd)
        v = (x @ P["v"].T + P["vb"]).reshape(B, n, nkv, hd)
        q, k = rope(q), rope(k)
        rep = nh // nkv
        k = np.repeat(k, rep, 2); v = np.repeat(v, rep, 2)
        s = np.einsum("bihd,bjhd->bhij", q, k) / np.sqrt(hd) + mask
        s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
        o = np.einsum("bhij,bjhd->bihd", s, v).reshape(B, n, d)
        X = X + o @ P["o"].T
        x = rms(X, P["fn"])
        return X + (silu(x @ P["g"].T) * (x @ P["u"].T)) @ P["dn"].T

    layers = []
    for l in range(L):
        tl = time.time()
        p = f"blk.{l}."
        P = dict(an=W(p+"attn_norm.weight"), fn=W(p+"ffn_norm.weight"),
                 q=W(p+"attn_q.weight"), k=W(p+"attn_k.weight"), v=W(p+"attn_v.weight"),
                 qb=W(p+"attn_q.bias"), kb=W(p+"attn_k.bias"), vb=W(p+"attn_v.bias"),
                 o=W(p+"attn_output.weight"), g=W(p+"ffn_gate.weight"), u=W(p+"ffn_up.weight"),
                 dn=W(p+"ffn_down.weight"))
        # sondas locais desta camada: perturba só a entrada da camada l
        hl = H[0]
        pd = rng.standard_normal((D, n, d)); pd /= np.linalg.norm(pd.reshape(D, -1), axis=1)[:, None, None]
        sl = a.rel * np.linalg.norm(hl)
        Y = block(np.concatenate([H, hl[None] + sl * pd], 0), P)
        H, Yp = Y[: 1 + D], Y[1 + D:]
        local = np.linalg.norm((Yp - H[0][None]).reshape(D, -1), axis=1) / sl
        g_decl = 1.0 + 0.05 * (P["an"].mean() + P["fn"].mean()) / 2.0   # fórmula da Entrega I
        e2e = np.linalg.norm((H[1:] - H[0][None]).reshape(D, -1), axis=1) / din
        layers.append(dict(layer=l, local_lower_bound_max=float(local.max()), local_mean=float(local.mean()),
                           declared_layer_gain=float(g_decl), e2e_lower_bound_max=float(e2e.max()),
                           hidden_norm=float(np.linalg.norm(H[0]))))
        print(f"camada {l:2d}: local>= {local.max():8.3f}  ganho declarado {g_decl:.4f}  "
              f"acumulado medido>= {e2e.max():10.3f}  ({time.time()-tl:.1f}s)", flush=True)
        del P

    gout = W("output_norm.weight")
    Z = rms(H[:, -1, :], gout)                               # estado final do último token
    e2e_final = np.linalg.norm(Z[1:] - Z[0][None], axis=1) / din
    # mesma razão em norma L-infinito (a norma usada na Entrega I)
    din_inf = scale * np.abs(dirs).reshape(D, -1).max(1)
    e2e_inf = np.abs(Z[1:] - Z[0][None]).max(1) / din_inf
    outW = W("output.weight")
    logits = Z[0] @ outW.T
    top = np.argsort(-logits)[:5]
    declared_G_total = float(np.prod([x["declared_layer_gain"] for x in layers]) * gout.mean())
    res = dict(model=a.ollama, gguf=a.gguf, prompt=PROMPT, n_tokens=n, directions=D, rel_step=a.rel,
               ollama_next_token=int(next_ollama), ollama_response=resp,
               numpy_top5=[int(t) for t in top], numpy_argmax_matches_ollama=bool(top[0] == next_ollama),
               top_margin_logit=float(logits[top[0]] - logits[top[1]]),
               declared_G_total_recomputed=declared_G_total,
               measured_e2e_lower_bound_max=float(e2e_final.max()),
               measured_e2e_lower_bound_mean=float(e2e_final.mean()),
               measured_e2e_linf_lower_bound_max=float(e2e_inf.max()),
               measured_e2e_linf_lower_bound_mean=float(e2e_inf.mean()),
               logit_margin_shift_max=float(np.abs(((Z[1:] - Z[0][None]) @ (outW[top[0]] - outW[top[1]]))).max()),
               product_of_local_lower_bounds=float(np.prod([x["local_lower_bound_max"] for x in layers])),
               layers=layers, seconds=time.time() - t0)
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "layers"}, indent=2))

if __name__ == "__main__":
    main()
