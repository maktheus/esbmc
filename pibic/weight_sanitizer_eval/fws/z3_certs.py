"""Certificados Z3 com o significado explicitado.

O problema apontado pela banca: o UNSAT pos-patch de "exists z>0: 0.125*z == 0"
vale por construcao. Este modulo nao esconde isso -- ele CALCULA.

Para cada propriedade emitimos:
  1. resultado com as constantes originais (espera-se SAT + testemunha);
  2. resultado com as constantes reparadas (espera-se UNSAT);
  3. a CONDICAO EQUIVALENTE obtida por eliminacao de quantificadores (tatica
     'qe' do Z3): a formula "exists entradas: violacao" reescrita apenas em
     termos dos parametros alterados. Se ela for algo como "gamma == 0",
     o certificado diz, literalmente, "a constante deixou de ser zero";
  4. decided_by_patched_constants_only: True quando nenhum outro peso ou dado
     do modelo participa da formula. Nesse caso o certificado atesta a
     transformacao, NAO o comportamento do modelo, e o texto do relatorio
     deve dizer isso.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from typing import Callable

import z3


@dataclass
class Property:
    pid: str
    description: str
    params: dict[str, tuple[float, float]]          # nome -> (original, reparado)
    builder: Callable[[dict, dict], z3.BoolRef]     # (params, entradas) -> violacao
    inputs: list[str]
    hypotheses: list[str] = field(default_factory=list)
    model_constants: list[str] = field(default_factory=list)  # outros pesos usados


def _check(prop: Property, which: int):
    s = z3.Solver()
    P = {k: z3.RealVal(v[which]) for k, v in prop.params.items()}
    X = {n: z3.Real(n) for n in prop.inputs}
    s.add(prop.builder(P, X))
    r = s.check()
    wit = None
    if r == z3.sat:
        m = s.model()
        wit = {n: str(m.eval(X[n], model_completion=True)) for n in prop.inputs}
    return str(r), wit


def equivalent_condition(prop: Property) -> str:
    P = {k: z3.Real(k) for k in prop.params}
    X = {n: z3.Real(n) for n in prop.inputs}
    phi = z3.Exists(list(X.values()), prop.builder(P, X))
    # qe2 (Bjorner & Janota) trata aritmetica nao-linear; 'qe' classico deixa
    # o Exists intacto em w*x*x e A*t.
    for tac in ("qe2", "qe"):
        res = z3.Then(tac, "ctx-solver-simplify")(phi)
        cond = z3.simplify(z3.And(*[f for g in res for f in g])) if len(res) else z3.BoolVal(False)
        if not z3.is_quantifier(cond) and "Exists" not in str(cond):
            return str(cond)
    return str(cond)


def certify(prop: Property) -> dict:
    r0, w0 = _check(prop, 0)
    r1, _ = _check(prop, 1)
    trivial = not prop.model_constants
    return {
        "property": prop.pid,
        "description": prop.description,
        "hypotheses": prop.hypotheses,
        "params": {k: {"original": v[0], "patched": v[1]} for k, v in prop.params.items()},
        "original": {"result": r0, "witness": w0},
        "patched": {"result": r1},
        "violation_exists_iff": equivalent_condition(prop),
        "decided_by_patched_constants_only": trivial,
        "interpretation": (
            "O UNSAT atesta apenas que a constante alterada saiu da regiao "
            "descrita em 'violation_exists_iff'. Nao demonstra efeito funcional; "
            "isso exige os experimentos de perplexidade/acuracia."
            if trivial else
            "A propriedade envolve outros parametros do modelo; o UNSAT depende "
            "deles e nao apenas da constante trocada."),
    }


# --- propriedades do relatorio -------------------------------------------------

def p01() -> Property:
    # gamma_i * z == 0 com z > 0 : a dimensao i da RMSNorm "apaga" o sinal
    return Property(
        "PATCH-01", "RMSNorm: exists z>0 tal que gamma*z == 0",
        {"gamma": (0.0, 0.125)},
        lambda P, X: z3.And(X["z"] > 0, P["gamma"] * X["z"] == 0),
        ["z"],
        ["aritmetica real (nao IEEE-754)", "um elemento de gamma por vez",
         "clipagem pre-RMS NAO modelada aqui (e operacao do motor de inferencia)"])


def p02() -> Property:
    # contribuicao de uma dimensao ao score q.k para tokens identicos (q = k = x)
    return Property(
        "PATCH-02", "Atencao: exists x!=0 tal que w*x*x < 0 (q=k=x)",
        {"w": (-0.281356, 0.281356)},
        lambda P, X: z3.And(X["x"] != 0, P["w"] * X["x"] * X["x"] < 0),
        ["x"],
        ["uma unica dimensao, uma unica cabeca, uma unica camada",
         "ignora softmax, demais dimensoes e conexoes residuais"])


def p03(dt: float = 0.04502, steps: int = 16, eps: float = 1e-30) -> Property:
    # retencao exp(A*dt*t) < eps para algum t em [1, steps].
    # exp nao e decidivel em Z3 sobre reais; trabalhamos em espaco log, que e
    # exato: exp(A*dt*t) < eps  <=>  A*dt*t < ln(eps). (Formula de grau 16
    # em r = exp(A*dt) faria a QE nao-linear travar.)
    import math
    ln_eps = math.log(eps)
    return Property(
        "PATCH-03", f"SSM: exists t em [1,{steps}] com retencao exp(A*dt*t) < {eps}",
        {"A": (-139.421265, -20.0)},
        lambda P, X: z3.And(X["t"] >= 1, X["t"] <= steps,
                            P["A"] * dt * X["t"] < ln_eps),
        ["t"],
        [f"dt fixo = {dt} (inferido do relatorio; no modelo real dt depende da entrada)",
         "aritmetica real; ver fws.retention para fp32/fp16/bf16"])


ALL = [p01, p02, p03]

if __name__ == "__main__":
    certs = [certify(f()) for f in ALL]
    out = json.dumps(certs, indent=2, ensure_ascii=False)
    if len(sys.argv) > 1:
        open(sys.argv[1], "w").write(out)
    print(out)
