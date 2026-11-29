# Formal Weight Sanitizer — kit de avaliação experimental

Resposta operacional aos três apontamentos da banca na Entrega Científica IV.
Este kit **não contém resultados de modelo**: ele produz os resultados. Nenhuma
tabela do relatório deve ser escrita à mão; toda célula sai de um log em `results/`.

| Apontamento | O que faltava | Onde é respondido |
|---|---|---|
| **Significância** — zeros, negativos e decaimentos tratados como defeito | Medir efeito funcional | `fws/ppl.py` (PPL + KL), `fws/prompts.py`, `fws/needle.py`, ablação M0–M9 em `config/variants.json` |
| **Rigor** — UNSAT vale por construção; PPL "intacta" não medida | Dizer o que o certificado prova; medir PPL | `fws/z3_certs.py` (condição equivalente por eliminação de quantificadores), `fws/retention.py` (fp32/fp16/bf16), `fws/stats.py` |
| **Originalidade** — PATCH-04 é template; faltam respostas reais | Separar configuração de peso; logs brutos | `fws/template.py`, grupos M6 × M7, logs JSONL com resposta bruta, raciocínio, tokens e latência |

## O que já foi calculado sem o modelo (reproduzível)

`python -m fws.z3_certs` — o Z3 reescreve cada "existe violação" só em termos da constante trocada:

| Patch | Original | Reparado | Violação existe **se e somente se** |
|---|---|---|---|
| PATCH-01 | SAT (z=1) | UNSAT | `gamma == 0` |
| PATCH-02 | SAT (x=1) | UNSAT | `w < 0` |
| PATCH-03 | SAT | UNSAT | `A < −95,897` (ε=1e-30, Δ=0,04502, T=16) |

Ou seja: o certificado de PATCH-01 diz literalmente "γ deixou de ser zero". Isso é
verdade, e é tudo o que ele diz. No PATCH-03, qualquer A ≥ −95,9 passaria;
−20 é uma escolha dentro dessa região que precisa de justificativa empírica.

`python -m fws.retention` — retenção após 16 passos, Δ inferido do próprio relatório (0,045017):

| A | Real | fp32 | fp16 | bf16 |
|---|---|---|---|---|
| −139,421265 | 2,441e-44 | 2,38e-44 (**subnormal**, ~2,4% de erro) | **0** | **0** |
| −20 | 5,544e-7 | 5,544e-7 | 5,36e-7 (subnormal) | 5,48e-7 |

Em fp16/bf16 a informação original é zerada de fato — um argumento técnico mais
forte que o da aritmética real. Mas ainda **não** prova perda funcional: o modelo
pode ter aprendido exatamente esse esquecimento. Precisa do teste `needle`.

## Como rodar a campanha

```bash
pip install gguf z3-solver numpy scipy
cp config/patches.example.json config/patches.json   # preencha tensores e índices reais
# congele config/preregistration.json (commit) ANTES de ver qualquer resultado
./run_campaign.sh modelo-F16.gguf wikitext-2-raw/wiki.test.raw
```

Benchmarks padrão via `lm-evaluation-harness`, servidor por variante:

```bash
llama-server -m results/.../models/modelo.M5.gguf --port 8080 -ngl 99
lm_eval --model local-completions \
  --model_args base_url=http://127.0.0.1:8080/v1/completions,tokenizer=<hf-id>,num_concurrent=1 \
  --tasks mmlu,gsm8k,hellaswag,ifeval --log_samples --output_path results/lm_eval_M5
```

`--log_samples` guarda acerto por item; `fws.stats.mcnemar_exact` usa esses pares.

## Regras que o kit impõe

1. **Pesos quantizados não são editados.** Patch no F16 → mesmo `llama-quantize` para todas as variantes.
2. **Clipagem pré-RMS não está no GGUF.** M2/M3/M9 ficam marcados `requires_engine_patch` e são pulados (e registrados em `skipped.txt`) até o kernel existir.
3. **Template é configuração.** M6 roda com `--chat-template-file`; M7 com `think:false`. Se M6 ≈ M7, o PATCH-04 não tem vantagem adicional.
4. **Não-inferioridade pelo IC, não pela média.** Margens de 1% PPL / 1 pp ficam em `preregistration.json`.
5. **O manifesto relê o binário.** Se o valor do relatório (`expected_old`) não bate com o arquivo, aparece em `mismatches_vs_report`.

## Testes

```bash
cd pibic && python -m pytest tests/test_weight_sanitizer_eval.py -q
```
