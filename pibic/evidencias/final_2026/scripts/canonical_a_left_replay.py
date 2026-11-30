"""Replay canonico da Property A-esquerda (fecha a pendencia da AUDITORIA_RODADA.md).

A auditoria de 2026-08-30 registrou que A-esquerda tinha "somente z=27, sem estado
completo" e nao podia ser reproduzida. O estado completo
    x=-0.3984  xd=4.8477  th=-0.1055  thd=-0.7305
veio do commit ec54f717a (branch claude/analyze-pibic-code-KfVX4, 2026-06-19),
que nao trazia log. Este script o REEXECUTA com o mesmo gerador de harness de
canonical_concrete_checks.py e o binario ESBMC 6.8.0 embarcado.

Propriedade A-esquerda: theta < -5,6 graus e theta_dot <= 0, mas F >= 0.
Em Q8.8: theta = -27/256 rad = -6,04 graus; theta_dot = -187/256 <= 0.

Dois harnesses, para que o resultado discrimine:
  * assert(z >= 0) deve dar SUCCESSFUL  -> a violacao existe neste estado;
  * assert(z <  0) deve dar FAILED      -> o oposto e falso (nao e vacuo).
Como nos demais replays: e verificacao do estado FIXO, nao prova universal.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import canonical_concrete_checks as ccc  # noqa: E402

STATE_FLOAT = (-0.3984, 4.8477, -0.1055, -0.7305)
STATE_Q = (-102, 1241, -27, -187)          # round(v*256); cada um e inteiro exato


def main() -> None:
    assert all(abs(q / 256 - f) < 5e-5 for q, f in zip(STATE_Q, STATE_FLOAT)), "estado nao e Q8.8"
    assert STATE_Q[2] / 256 < -0.0977 and STATE_Q[3] <= 0, "pre-condicao da Property A-esquerda"
    if platform.system() != "Windows":
        ccc.ESBMC = ccc.CART / ".." / "QNNVerifier" / "esbmc-6.8.0" / "esbmc"
    ccc.QW = json.loads(ccc.Q_PATH.read_text(encoding="utf-8"))
    ccc.HARNESS.mkdir(parents=True, exist_ok=True)
    ccc.LOGS.mkdir(parents=True, exist_ok=True)
    viol = ccc.run("property_a_left_replay", ccc.harness("property_a_left_replay", STATE_Q, "z >= 0"), timeout=120)
    neg = ccc.run("property_a_left_negation", ccc.harness("property_a_left_negation", STATE_Q, "z < 0"), timeout=120)
    ok = viol["status"] == "SUCCESSFUL" and neg["status"] == "FAILED"
    result = {
        "method": "ESBMC_concrete_replay",
        "esbmc": str(ccc.ESBMC),
        "weights_sha256": ccc.sha256(ccc.Q_PATH),
        "state_float": STATE_FLOAT,
        "state_q88": STATE_Q,
        "source_of_state": "commit ec54f717a (claude/analyze-pibic-code-KfVX4), sem log original",
        "checks": {"violation_z_ge_0": viol, "negation_z_lt_0": neg},
        "reproduced": ok,
        "interpretation": "reproduced=true: o ator Q8.8 produz F >= 0 neste estado (violacao confirmada) e a "
                          "assercao oposta falha, logo o harness discrimina. Replay de estado fixo, nao prova universal.",
    }
    out = ccc.EVID / "outputs" / "a_left_replay.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("state_q88", "reproduced")}, ensure_ascii=False),
          viol["status"], neg["status"])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
