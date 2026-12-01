# -*- coding: utf-8 -*-
"""Revisão da Entrega I: certificado de robustez local VÁLIDO por propagação de intervalos (IBP).

Propriedade: para toda entrada cujos embeddings dos tokens da leitura do sensor ("97")
estejam numa bola L-infinito de raio eps em torno dos embeddings reais, o token de
saída continua o mesmo (margem do logit vencedor > 0 contra todos os 152.064 tokens).

Todas as subcamadas entram na propagação: RMSNorm, projeções Q/K/V com viés, RoPE,
produto Q·K, softmax, soma ponderada de V, projeção de saída, FFN SwiGLU, residuais e
norma final. Cada operação usa uma regra de intervalo correta (sound) para a aritmética
real sobre os pesos desquantizados; o cálculo é em float64. O resultado certifica o
modelo matemático definido pelos pesos do GGUF, e não os arredondamentos float16/32 do
motor de inferência.

Uso: python ibp_certificado.py <arquivo.gguf> <modelo_ollama> <saida.json>
"""
import json, sys, time, urllib.request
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
    return r["context"][:-r["eval_count"]]

def imul(al, ah, bl, bh):
    p = np.stack([al * bl, al * bh, ah * bl, ah * bh])
    return p.min(0), p.max(0)

def main(path, model, out):
    t0 = time.time()
    R = GGUFReader(path)
    F = {k: f.parts[-1][0] for k, f in R.fields.items() if k.startswith("qwen2.")}
    T = {t.name: t for t in R.tensors}
    vocab = [p.tobytes().decode("utf-8", "replace") for p in R.fields["tokenizer.ggml.tokens"].parts[5::2]] \
        if False else None
    toks_field = R.fields["tokenizer.ggml.tokens"]
    vocab = [bytes(toks_field.parts[i]).decode("utf-8", "replace") for i in toks_field.data]
    L, d = int(F["qwen2.block_count"]), int(F["qwen2.embedding_length"])
    nh, nkv = int(F["qwen2.attention.head_count"]), int(F["qwen2.attention.head_count_kv"])
    hd, theta, eps_n = d // nh, float(F["qwen2.rope.freq_base"]), float(F["qwen2.attention.layer_norm_rms_epsilon"])
    W = lambda n: dequantize(T[n].data, T[n].tensor_type).astype(np.float64)

    toks = ollama_tokens(model, PROMPT)
    n = len(toks)
    strs = [vocab[t] for t in toks]
    # posições da leitura do sensor: os dígitos "9","7" logo após "reads"
    i_reads = max(i for i, s in enumerate(strs) if "reads" in s)
    sensor = [i for i in range(i_reads + 1, i_reads + 4) if strs[i].strip().isdigit()]
    print("tokens do sensor:", [(i, strs[i]) for i in sensor])

    E = W("token_embd.weight")[np.array(toks)] if False else \
        dequantize(T["token_embd.weight"].data[np.array(toks)], T["token_embd.weight"].tensor_type).astype(np.float64)

    pos = np.arange(n); inv = theta ** (-np.arange(0, hd, 2) / hd); ang = pos[:, None] * inv[None]
    cs, sn = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    causal = np.tril(np.ones((n, n), bool))

    def lin(lo, hi, Wm, Wa, b=None):
        c, r = (lo + hi) / 2, (hi - lo) / 2
        yc = c @ Wm.T + (0 if b is None else b); yr = r @ Wa.T
        return yc - yr, yc + yr

    def rms(lo, hi, g):
        sq_hi = np.maximum(lo * lo, hi * hi)
        sq_lo = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(lo * lo, hi * hi))
        r_lo = np.sqrt(sq_lo.mean(-1, keepdims=True) + eps_n); r_hi = np.sqrt(sq_hi.mean(-1, keepdims=True) + eps_n)
        a_lo, a_hi = np.minimum(lo * g, hi * g), np.maximum(lo * g, hi * g)
        return imul(a_lo, a_hi, 1 / r_hi, 1 / r_lo)

    def rope(lo, hi):
        c, r = (lo + hi) / 2, (hi - lo) / 2
        c1, c2, r1, r2 = c[..., :hd // 2], c[..., hd // 2:], r[..., :hd // 2], r[..., hd // 2:]
        yc = np.concatenate([c1 * cs - c2 * sn, c1 * sn + c2 * cs], -1)
        yr = np.concatenate([r1 * np.abs(cs) + r2 * np.abs(sn), r1 * np.abs(sn) + r2 * np.abs(cs)], -1)
        return yc - yr, yc + yr

    def silu(z): return z / (1 + np.exp(-z))
    def isilu(lo, hi):
        a, b = silu(lo), silu(hi)
        mn = np.where((lo < -1.2784645) & (hi > -1.2784645), -0.2784645, np.minimum(a, b))
        return mn, np.maximum(a, b)

    def layer(l, lo, hi):
        p = f"blk.{l}."
        an, fn = W(p + "attn_norm.weight"), W(p + "ffn_norm.weight")
        xl, xh = rms(lo, hi, an)
        qW, kW, vW, oW = W(p+"attn_q.weight"), W(p+"attn_k.weight"), W(p+"attn_v.weight"), W(p+"attn_output.weight")
        ql, qh = lin(xl, xh, qW, np.abs(qW), W(p+"attn_q.bias"))
        kl, kh = lin(xl, xh, kW, np.abs(kW), W(p+"attn_k.bias"))
        vl, vh = lin(xl, xh, vW, np.abs(vW), W(p+"attn_v.bias"))
        ql, qh = rope(ql.reshape(n, nh, hd), qh.reshape(n, nh, hd))
        kl, kh = rope(kl.reshape(n, nkv, hd), kh.reshape(n, nkv, hd))
        rep = nh // nkv
        kl, kh = np.repeat(kl, rep, 1), np.repeat(kh, rep, 1)
        vl, vh = np.repeat(vl.reshape(n, nkv, hd), rep, 1), np.repeat(vh.reshape(n, nkv, hd), rep, 1)
        # scores[h,i,j] = sum_d q[i,h,d] k[j,h,d] / sqrt(hd)
        sl = np.zeros((nh, n, n)); sh = np.zeros((nh, n, n))
        for i in range(n):
            pl, ph = imul(ql[i][None], qh[i][None], kl[: i + 1], kh[: i + 1])   # (j, h, d)
            sl[:, i, : i + 1] = pl.sum(-1).T / np.sqrt(hd); sh[:, i, : i + 1] = ph.sum(-1).T / np.sqrt(hd)
        # softmax intervalar: p_ij em [e^lo_ij/(e^lo_ij+sum_k!=j e^hi_ik), e^hi_ij/(e^hi_ij+sum_k!=j e^lo_ik)]
        m = np.where(causal, sh, -np.inf).max(-1, keepdims=True)
        el = np.exp(np.where(causal, sl - m, -np.inf)); eh = np.exp(np.where(causal, sh - m, -np.inf))
        Sl, Sh = el.sum(-1, keepdims=True), eh.sum(-1, keepdims=True)
        den_l, den_h = el + (Sh - eh), eh + (Sl - el)
        pl = np.divide(el, den_l, out=np.zeros_like(el), where=den_l > 0)
        ph = np.minimum(1.0, np.divide(eh, den_h, out=np.ones_like(eh), where=den_h > 0))
        pl = np.where(causal, pl, 0.0); ph = np.where(causal, ph, 0.0)
        # o[i,h,:] = sum_j p[h,i,j] v[j,h,:]   (p >= 0)
        ol = np.einsum("hij,jhd->ihd", pl, np.where(vl > 0, vl, 0)) + np.einsum("hij,jhd->ihd", ph, np.where(vl < 0, vl, 0))
        oh = np.einsum("hij,jhd->ihd", ph, np.where(vh > 0, vh, 0)) + np.einsum("hij,jhd->ihd", pl, np.where(vh < 0, vh, 0))
        al, ah = lin(ol.reshape(n, d), oh.reshape(n, d), oW, np.abs(oW))
        lo, hi = lo + al, hi + ah
        del qW, kW, vW, oW
        xl, xh = rms(lo, hi, fn)
        gW, uW, dW = W(p+"ffn_gate.weight"), W(p+"ffn_up.weight"), W(p+"ffn_down.weight")
        gl, gh = isilu(*lin(xl, xh, gW, np.abs(gW)))
        ul, uh = lin(xl, xh, uW, np.abs(uW))
        hl, hh = imul(gl, gh, ul, uh)
        fl, fh = lin(hl, hh, dW, np.abs(dW))
        lo, hi = lo + fl, hi + fh
        del gW, uW, dW
        return lo, hi

    def head(lo, hi):
        zl, zh = rms(lo[-1:], hi[-1:], W("output_norm.weight"))
        Wout = W("output.weight")
        c, r = ((zl + zh) / 2)[0], ((zh - zl) / 2)[0]
        win = int(np.argmax(Wout @ c))
        D = Wout[win][None] - Wout
        m = D @ c - np.abs(D) @ r
        m[win] = np.inf
        return win, float(m.min())

    # passagem nominal (intervalos de largura zero = forward exato), guardando o estado de entrada de cada camada
    Hs = [E]
    lo = hi = E
    for l in range(L):
        lo, hi = layer(l, lo, hi); Hs.append(lo)
    win0, marg0 = head(lo, hi)
    print(f"nominal: token {win0} {vocab[win0]!r}, margem {marg0:.4f} ({time.time()-t0:.0f}s)", flush=True)

    def certify(K, eps, rows):
        lo, hi = Hs[K].copy(), Hs[K].copy()
        lo[rows] -= eps; hi[rows] += eps
        widths = []
        for l in range(K, L):
            lo, hi = layer(l, lo, hi)
            w = float(np.nan_to_num((hi - lo)[-1].max(), nan=np.inf)); widths.append(w)
            if not np.isfinite(w) or w > 1e6:
                return False, -np.inf, widths
        win, worst = head(lo, hi)
        return bool(win == win0 and worst > 0), worst, widths

    # A) rede inteira, tokens do sensor perturbados no embedding
    full = []
    for eps in [1e-12, 1e-10, 1e-8, 1e-7]:
        ok, worst, widths = certify(0, eps, sensor)
        full.append(dict(eps=eps, certified=ok, worst_margin_lower_bound=worst, widths=widths))
        print(f"[A] eps={eps:.0e} camadas={len(widths)} certificado={ok} ({time.time()-t0:.0f}s)", flush=True)
        if not ok: break

    # B) a partir da camada K, perturbando o estado do último token; maior eps certificado (bisseção em log10)
    depth = []
    for K in [L, L - 1, L - 2, L - 4, L - 8]:
        a_, b_ = -12.0, 1.0
        best = None
        for _ in range(10):
            m = (a_ + b_) / 2
            ok, worst, widths = certify(K, 10 ** m, [n - 1])
            if ok: a_, best = m, dict(eps=10 ** m, worst_margin_lower_bound=worst)
            else: b_ = m
        depth.append(dict(start_layer=K, layers_after=L - K, max_certified_eps=(10 ** a_ if best else 0.0),
                          detail=best))
        print(f"[B] K={K} ({L-K} camadas + cabeça): maior eps certificado ~ {10**a_ if best else 0:.3e} ({time.time()-t0:.0f}s)", flush=True)

    json.dump(dict(model=model, gguf=path, prompt=PROMPT, nominal_token=win0, nominal_token_str=vocab[win0],
                   nominal_margin=marg0, sensor_token_positions=sensor, sensor_tokens=[strs[i] for i in sensor],
                   full_model_sensor_embeddings=full, depth_last_token=depth,
                   note="IBP sound para a aritmética real sobre os pesos desquantizados (float64); norma L-infinito",
                   seconds=time.time() - t0), open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main(*sys.argv[1:4])
