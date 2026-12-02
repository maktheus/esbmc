# HANDOFF — revisão dos trabalhos da PGENE601 (estado em 01/12/2026)

> **Comece por aqui.** Este arquivo é o índice para retomar o trabalho (pessoa ou LLM). Branch:
> `revisao-professor-entregas-i-iv`. Regra do projeto: número sem log não é resultado.

## 1. Contexto em 5 linhas

- Disciplina PGENE601/PPGINF554 (Prof. Lucas Cordeiro), mestrado PPGEE/UFAM, aluno Matheus Serrão Uchôa.
- Pergunta do projeto: é possível dar garantia formal sobre um LLM (não determinístico) que controla uma planta?
- No semestre foram entregues 5 trabalhos (seção 2). O professor avaliou dois deles e apontou: cota de
  amplificação inválida, provas UNSAT “por construção”, falta de medição de comportamento.
- Em 30/11–01/12 tudo foi revisado com medições nos modelos reais e foi acrescentado um filtro verificado (escudo).
- **Apresentação final: 01/12/2026, 17:15–17:30. Artigo do projeto: prazo 06/12/2026.**

## 2. Os cinco trabalhos (nomes usados na apresentação)

| Nome | Arquivo original | Revisão |
|---|---|---|
| Estudo comparativo (Qwen2.5-7B × Nimble-9B) | `llm_verification/relatorio_1_*.tex` | `llm_verification/revisao_entrega1/README.md` |
| Análise dos Qwen maiores (Qwen3-14B, Qwen 3.8 27B) | `llm_verification/relatorio_2_*.tex` | `llm_verification/revisao_entrega2/ANALISE.md` |
| Auditoria dos pesos do 27B | `llm_verification/relatorio_3_*.tex` | `pibic/weight_sanitizer_eval/RESULTADOS_JABIL.md` |
| Correção dos pesos (sanitizador) | `llm_verification/relatorio_4_*.tex` | `pibic/weight_sanitizer_eval/RESULTADOS_JABIL.md` |
| Plano de avaliação (Entrega V) | Drive: `entrega_5.pdf` | executado em `pibic/weight_sanitizer_eval/` |

## 3. Resultados (todos com log no repositório)

| Pergunta | Resultado | Evidência |
|---|---|---|
| A cota de amplificação vale? | Não: previsto 12,5×, medido ≥ 801× (pior coordenada) no Qwen2.5-7B | `revisao_entrega1/lipschitz_*.json` |
| Existe cota válida? | Sim, por propagação de intervalos, mas vácua a partir de 2 camadas | `revisao_entrega1/ibp_*.json` |
| A arquitetura do 27B está certa? | Não: são 16 atenção + 48 espaço de estados (o texto dizia 49 + 16) | `revisao_entrega2/ANALISE.md` |
| As correções mudam o 27B? | Pesos: não (nulos +0,16% PPL); recorte pré-RMS (M2): +2,36% PPL, reprova; template não carrega | `weight_sanitizer_eval/results/jabil/20261130-185909/` |
| O LLM erra no tanque? | Sim: Qwen texto livre 15/15 transbordos; Nimble 0/15 | `revisao_entrega1/comparacao_q4_q8.json`, `nimble_supervisorio.json` |
| Garantia formal útil? | Sim, no laço fechado: ESBMC prova por k-indução que o tanque nunca transborda com limiar ≤ 935 e acha contraexemplo com ≥ 940 | `pibic/escudo_supervisor/malha_fechada.c`, `mf_*.esbmc.log` |

## 4. Entregáveis da disciplina

| Item | Onde | Estado |
|---|---|---|
| Apresentação (versão final, 3D/motion, 15 slides) | `pibic/apresentacao/pgene601_final_3d.html` (artifact privado do aluno) | pronta |
| Roteiro de fala | `pibic/apresentacao/roteiro_fala.md` | pronto |
| Deck alternativo (tipo Slides, exporta PPTX) | `pibic/apresentacao/deck_final/` | pronto, menos atualizado |
| Levantamento das entregas e lacunas | `pibic/ENTREGAS_PGENE601.md` | pronto |
| Delta retroativo de 29/09 | `pibic/deltas/delta_semana_2026-09-29.md` | pronto |
| **Artigo do projeto (06/12)** | — | **não escrito**; critérios em `pibic/ENTREGAS_PGENE601.md` |

## 5. Pendências técnicas

| Pendência | Situação | Como continuar |
|---|---|---|
| Clipagem pré-RMS no 27B | **M2 medido**: PPL +2,36% [+1,73; +2,99], reprova o critério de 1% (`weight_sanitizer_eval/RESULTADOS_JABIL.md` §6, logs em `results/jabil/m239/`). **M3 e M9 pendentes**: M1.gguf e M8.gguf não terminaram de copiar da Jabil (conexão cai) | rodar `gpu/jabil/copia_27b.sh` (repete até o tamanho bater) e `QUAIS="M3 M9" bash gpu/jabil/m239_local.sh /root/fws/m27 /root/fws/data27 /root/fws/runs_m239` no WSL |
| Máquina Jabil (27B real) | `ssh msuchoa_local@<IP>`; IP muda (era 10.56.36.72, depois .64); caiu em 01/12 10h58 | confira a chave ED25519 `SHA256:GTPlnhEz…` antes de aceitar IP novo |
| Escudo em malha fechada (k-indução) | **feito** (limiar seguro 935) | `pibic/escudo_supervisor/README.md` |
| Cota mais justa que intervalos (CROWN) | não feito | — |
| Amplificação no Nimble (qwen35) | não feito; exige forward Gated DeltaNet | — |
| C4, GSM8K, IFEval, RULER | não medidos | dados não baixados |

## 6. Teste do patch de clipagem no Nimble-9B

Script: `pibic/weight_sanitizer_eval/gpu/jabil/teste_clip_nimble.sh`. Resultado: patch desligado dá KL 0 (não altera o modelo); τ = 16 em 8 pontos piora a perplexidade em 1,01%;
τ = 1 piora 68% (controle). Logs em `pibic/weight_sanitizer_eval/results/clip_nimble/`; detalhes em `CONTINUAR.md`.

## 7. Apresentação: passos por clique

Os slides 10, 11, 13 e 15 têm etapas (`data-step`): seta/clique revela a próxima antes de mudar de slide. O roteiro marca *(clique)*.

## 8. Armadilhas conhecidas

- Logs do PowerShell 5 saem em UTF-16 e com “±” corrompido (`analyze_jabil.py` trata).
- Tarefa agendada na Jabil não lê a pasta do Administrador (copiar o GGUF; usar o Python do WindowsApps).
- `reasoning_effort="none"` quebra o template do Qwen 3.8; use `enable_thinking=false`.
- No Git Bash, comandos `wsl ... bash -c '...'` têm caminhos `/root/...` reescritos: use `MSYS_NO_PATHCONV=1` ou
  um script em arquivo.
- ESBMC 6.8 no Windows: sem `assert.h`; use `__ESBMC_assert`. Com `__ESBMC_assume` o rastro imprime valores fora
  do domínio; construa o domínio por aritmética (`nondet_uint() % N`).
- Nesta máquina, `qwen3.8:27b` no Ollama é apelido do Qwen3-14B; o 27B real só existe na Jabil.


## Atualização 01/12/2026 17:30: M3 e M9 medidos
M3 (+2,54% PPL) e M9 (+2,61%) NÃO são não inferiores; M1 e M8 (só pesos) são. A clipagem pré-RMS τ=16 é o que degrada. Detalhes em `pibic/weight_sanitizer_eval/RESULTADOS_JABIL.md` §7. Logs em `results/jabil/m239/`. Não resta nada a rodar na GPU; faltam apenas C4/GSM8K/IFEval/RULER (não medidos).

## Correção 02/12/2026: o limite válido de Lipschitz/IBP JÁ existe
Texto anterior dizendo que "não foi medido" estava errado. `llm_verification/revisao_entrega1/ibp_certificado.py` propaga intervalos por RMSNorm, atenção GQA+RoPE, softmax intervalar, SwiGLU e residuais no Qwen2.5-7B (ver README §1.3). Resultado: cota válida, porém vácua para mais de uma camada (só cabeça de saída ε=0,11; 1 camada ε=3,5e-9). O que falta é uma cota mais justa que IBP (CROWN/auto_LiRPA ou divisão de domínio): trabalho futuro declarado, não feito.
