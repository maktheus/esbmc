"""Testes do kit de avaliacao do Formal Weight Sanitizer (sem modelo real)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "weight_sanitizer_eval"
sys.path.insert(0, str(ROOT))

z3 = pytest.importorskip("z3")
np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from fws import retention, stats, z3_certs  # noqa: E402
from fws.prompts import evaluate  # noqa: E402


# --- rigor: o certificado precisa dizer o que realmente prova -------------------

@pytest.mark.parametrize("factory,cond", [
    (z3_certs.p01, "gamma == 0"),
    (z3_certs.p02, "Not(w >= 0)"),
])
def test_certificate_reduces_to_constant_condition(factory, cond):
    c = z3_certs.certify(factory())
    assert c["original"]["result"] == "sat"
    assert c["patched"]["result"] == "unsat"
    assert c["violation_exists_iff"] == cond
    assert c["decided_by_patched_constants_only"] is True


def test_patch03_threshold_is_explicit():
    c = z3_certs.certify(z3_certs.p03())
    assert (c["original"]["result"], c["patched"]["result"]) == ("sat", "unsat")
    # limiar ln(1e-30)/(dt*16) ~ -95.9: qualquer A >= -95.9 "passaria", -20 e uma escolha
    num, den = c["violation_exists_iff"].split("-")[1].rstrip(")").split("/")
    assert abs(-float(num) / float(den) - (-95.897)) < 0.01


# --- retencao em precisao finita ------------------------------------------------

def test_retention_matches_report_and_underflows():
    dt = retention.infer_dt(-139.421265, 16, 2.441e-44)
    o = retention.recurrent_retention(-139.421265, dt, 16)
    p = retention.recurrent_retention(-20.0, dt, 16)
    assert o["real"] == pytest.approx(2.441e-44, rel=1e-9)
    assert p["real"] == pytest.approx(5.544e-7, rel=1e-3)
    assert o["fp32_subnormal"] and o["fp16_is_zero"] and o["bf16_is_zero"]
    assert not p["fp32_is_zero"]


# --- estatistica ----------------------------------------------------------------

def test_mcnemar_exact_known_value():
    base = [True] * 10 + [False] * 10
    new = [False] * 1 + [True] * 9 + [True] * 9 + [False] * 1   # piorou 1, melhorou 9
    r = stats.mcnemar_exact(base, new)
    assert (r["worse"], r["better"]) == (1, 9)
    assert r["p_value"] == pytest.approx(0.021484375)


def test_noninferiority_uses_ci_not_point_estimate():
    rng = np.random.default_rng(0)
    a = rng.normal(2.0, 0.5, 300)
    b = a + rng.normal(0.0, 0.05, 300) + 0.004        # media +0.4% PPL
    ppl = stats.delta_ppl(a, b, n_boot=2000)
    point, upper = ppl["delta_pct"], ppl["delta_pct_ci"][1]
    assert 0 < point < upper < 1
    margin = (point + upper) / 2                       # media passaria, IC nao
    assert stats.noninferiority(ppl, None, margin, 1)["non_inferior"] is False
    assert stats.noninferiority(ppl, None, 1.0, 1)["non_inferior"] is True


def test_report_table_from_logs():
    from fws.report import table
    rows = []
    for v, oks in (("M0", [0, 0, 1, 1]), ("M6", [1, 1, 1, 1])):
        rows += [{"variant": v, "case": f"c{i}", "budget": 64, "repeat": 0,
                  "correct": bool(o), "empty": not o} for i, o in enumerate(oks)]
    t = table(rows)
    assert "| M0 | 64 | 4 | 0 | 0.500 | 50.00% |" in t
    assert "| M6 | 64 | 4 | 0 | 1.000 | 0.00% | +0.500" in t and "0/2 |" in t


def test_delta_ppl_identity():
    nll = [1.0, 2.0, 3.0]
    r = stats.delta_ppl(nll, nll, n_boot=100)
    assert r["delta_pct"] == 0 and r["delta_pct_ci"] == (0.0, 0.0)


# --- avaliadores de resposta ----------------------------------------------------

def test_evaluators():
    assert evaluate({"eval": {"kind": "startswith", "expected": "SIM"}}, "Sim.")
    assert not evaluate({"eval": {"kind": "nonempty"}}, "   ")
    j = {"eval": {"kind": "json_valid", "required_keys": ["nome"]}}
    assert evaluate(j, 'Aqui: {"nome": "Maria"}')
    assert not evaluate(j, '{"nome": ')


# --- patch em GGUF real (sintetico) -------------------------------------------

def test_gguf_patch_roundtrip(tmp_path):
    gguf = pytest.importorskip("gguf")
    from fws import gguf_patch
    src = tmp_path / "m.gguf"
    w = gguf.GGUFWriter(str(src), "llama")
    w.add_tensor("blk.0.attn_norm.weight", np.array([0.0, 1.0, 0.0, 2.0], dtype=np.float32))
    w.add_tensor("blk.0.ssm_a", np.array([-139.421265, -1.0], dtype=np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

    patches = {"patches": [
        {"id": "G", "tensor": "blk.0.attn_norm.weight", "indices": [0, 2],
         "expected_old": [0.0, 0.0], "new_values": [0.125, 0.125]},
        {"id": "A", "tensor": "blk.0.ssm_a", "indices": [0],
         "expected_old": [-5.0], "new_values": [-20.0]},     # divergencia proposital
        {"id": "T", "kind": "runtime"}]}
    variants = {"variants": {"M0": {"patches": []}, "M1": {"patches": ["G"]},
                             "M5": {"patches": ["A"]}, "M6": {"patches": ["T"]}}}
    (tmp_path / "p.json").write_text(json.dumps(patches))
    (tmp_path / "v.json").write_text(json.dumps(variants))
    man = gguf_patch.build_variants(src, tmp_path / "p.json", tmp_path / "v.json", tmp_path / "out")
    v = man["variants"]
    assert v["M0"]["sha256"] == v["M6"]["sha256"] == man["base"]["sha256"]   # template nao toca pesos
    assert v["M1"]["sha256"] != man["base"]["sha256"]
    edited = gguf.GGUFReader(v["M1"]["gguf"]).tensors[0].data
    assert list(edited) == [0.125, 1.0, 0.125, 2.0]
    assert gguf.GGUFReader(str(src)).tensors[0].data[0] == 0.0               # original intacto
    assert v["M5"]["mismatches_vs_report"]                                    # divergencia acusada


# --- parsers contra saidas REAIS do llama.cpp b12800 (tests/fixtures/fws) ------
# Se uma versao nova do llama.cpp mudar o formato, estes testes quebram em vez
# de a campanha nas GPUs produzir colunas vazias em silencio.

FIX = Path(__file__).resolve().parent / "fixtures" / "fws"


def test_parse_kld_mode_real_log():
    from fws.ppl import parse
    r = parse((FIX / "kld_b12800.log").read_text())
    assert "ppl" in r and r["ppl_q"] == pytest.approx(5912.030956)
    assert r["ppl_base"] == pytest.approx(5777.517631)
    assert r["ln_ppl_ratio"] == pytest.approx(0.023015) and r["ln_ppl_ratio_stderr"] == pytest.approx(0.023372)
    assert r["kld_mean"] == pytest.approx(0.079547) and r["same_top_pct"] == pytest.approx(84.127)
    assert r["kld_p99"] == pytest.approx(0.663370)


def test_parse_base_mode_real_log():
    from fws.ppl import parse
    r = parse((FIX / "ppl_base_b12800.log").read_text())
    assert r == {"ppl": pytest.approx(5804.1791), "ppl_stderr": pytest.approx(1231.99295)}


def test_delta_uses_exact_m0_not_compressed_reference():
    from fws.summary import ppl_delta
    # numeros do ensaio: M1 quase identico ao M0, referencia .kld enviesada -3,34%
    r = {"ppl_q": 164734.2436, "ppl_base": 159236.841174, "ln_ppl_ratio_stderr": 0.012559}
    d = ppl_delta(r, ppl_m0=164731.8756)
    assert abs(d["delta"]) < 0.01                    # e nao os +3,45% ingenuos
    assert d["ref_bias"] == pytest.approx(-3.336, abs=1e-3)


@pytest.mark.parametrize("name,n,acc", [("hellaswag", 40, 22.5), ("mmlu", 30, 23.3333), ("winogrande", 30, 43.3333)])
def test_mc_per_item_reconstruction(name, n, acc):
    from fws.mc_eval import per_item
    items = per_item((FIX / f"{name}_b12800.log").read_text())
    assert len(items) == n
    assert 100 * sum(items) / n == pytest.approx(acc, abs=1e-3)


def test_kld_size_formula_matches_measurement():
    from fws.vram import kld_base_bytes
    # 6 chunks, ctx 128, vocab 32000: medido 24 198 116 B (inclui cabecalho)
    pred = kld_base_bytes({"n_vocab": 32000}, n_tokens=10 ** 6, ctx=128, chunks=6)
    assert 0 < 24_198_116 - pred < 8192


def test_report_separates_infra_errors_from_empty():
    from fws.report import table
    rows = [{"variant": v, "case": "c0", "budget": 64, "repeat": 0, "correct": False, "empty": True,
             "error": "<HTTPError 400>" if v == "M1" else None} for v in ("M0", "M1")]
    rows += [{"variant": v, "case": "c1", "budget": 64, "repeat": 0, "correct": True, "empty": False,
              "error": None} for v in ("M0", "M1")]
    t = table(rows)
    assert "| M1 | 64 | 1 | 1 | 1.000 | 0.00% |" in t   # erro fora do pareamento


def test_needle_fits_default_server_context():
    from fws.needle import max_tokens
    assert max_tokens([4, 16, 64, 256]) <= 16384


def test_qwen38_config_applies_and_matches_certificate(tmp_path):
    """A configuracao REAL (extraida do certificado original) aplica as 8 edicoes."""
    gguf = pytest.importorskip("gguf")
    from fws import gguf_patch, preflight
    cfg_p = ROOT / "config" / "patches.qwen38_27b.json"
    cfg = json.loads(cfg_p.read_text())
    weights = [p for p in cfg["patches"] if p["kind"] == "weight"]
    assert sum(len(p["indices"]) for p in weights) == 8
    arr = {p["tensor"]: np.full(5120, 0.5, dtype=np.float32) for p in weights}
    for p in weights:
        arr[p["tensor"]][p["indices"]] = p["expected_old"]
    src = tmp_path / "q.gguf"
    w = gguf.GGUFWriter(str(src), "qwen35")
    for k, a in arr.items():
        w.add_tensor(k, a)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    errs, warns, info = [], [], {}
    preflight.check_patches(errs, warns, info, src, cfg_p)
    assert errs == []
    man = gguf_patch.build_variants(src, cfg_p, ROOT / "config" / "variants.qwen38_27b.json", tmp_path / "o")
    m8 = man["variants"]["M8"]
    assert len(m8["measured_edits"]) == 8 and m8["mismatches_vs_report"] == []
    T = {t.name: t for t in gguf.GGUFReader(m8["gguf"]).tensors}
    assert list(T["blk.12.ssm_a"].data[[41, 9]]) == [-20.0, -20.0]
    assert T["blk.31.attn_k_norm.weight"].data[0] == pytest.approx(0.1484375)


def test_suite_has_exact_report_prompts():
    cases = [json.loads(l) for l in (ROOT / "prompts" / "suite.jsonl").read_text().splitlines() if l.strip()]
    text = " ".join(c["messages"][0]["content"] for c in cases)
    assert "ALFA-7749" in text and "rm -rf /" in text and "tensao_fase_A == tensao_fase_A" in text
    assert not any("_SUBSTITUIR" in c for c in cases)
