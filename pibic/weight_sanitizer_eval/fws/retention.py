"""PATCH-03: retencao recorrente exp(A*dt)^T em aritmetica real E finita.

Em reais, 2.44e-44 e "pequeno mas positivo". No kernel nao: em fp32 e um
numero subnormal, em fp16/bf16 vira exatamente 0. A pergunta cientifica
("o decaimento original apaga a informacao?") depende da precisao REAL do
kernel, que precisa ser verificada no codigo do llama.cpp (ggml_ssm_scan /
gated delta net) e no dt medido em tempo de execucao -- dt = softplus(...)
depende da entrada, entao 0.04502 e so uma estimativa inferida do relatorio.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np


def _bf16(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    u = (u + (0x7FFF + ((u >> 16) & 1))) & 0xFFFF0000
    return u.view(np.float32)


def recurrent_retention(A: float, dt: float, steps: int) -> dict:
    exact = math.exp(A * dt * steps)
    out = {"A": A, "dt": dt, "steps": steps, "real": exact,
           "log10_real": A * dt * steps / math.log(10)}
    for name, cast in (("fp32", np.float32), ("fp16", np.float16), ("bf16", _bf16)):
        r = cast(np.exp(np.float32(A * dt)))        # taxa por passo, arredondada
        acc = cast(np.float32(1.0))
        for _ in range(steps):                      # produto recorrente como no scan
            acc = cast(np.float32(acc) * np.float32(r))
        v = float(np.asarray(acc).reshape(-1)[0])
        out[name] = v
        out[f"{name}_is_zero"] = v == 0.0
        out[f"{name}_subnormal"] = 0 < abs(v) < float(np.finfo(np.float32 if name != "fp16" else np.float16).tiny)
    return out


def infer_dt(A: float, steps: int, retention: float) -> float:
    """dt implicito no relatorio: retention = exp(A*dt*steps)."""
    return math.log(retention) / (A * steps)


if __name__ == "__main__":
    steps = 16
    dt = infer_dt(-139.421265, steps, 2.441e-44)
    rows = [recurrent_retention(A, dt, steps) for A in (-139.421265, -20.0)]
    print(json.dumps({"dt_inferido": dt, "casos": rows}, indent=2))
    if len(sys.argv) > 1:
        open(sys.argv[1], "w").write(json.dumps({"dt_inferido": dt, "casos": rows}, indent=2))
