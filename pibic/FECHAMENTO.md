# Fechamento do projeto — 2026-11-29

Estado final do repositório na `main`: o que foi entregue, o que foi verificado
no fechamento, o que ficou de fora (e por quê) e o que continua pendente. O
backlog detalhado, com a procedência de cada evidência, segue em
[`KANBAN.md`](KANBAN.md). A regra do projeto continua valendo aqui: **número sem
log não é resultado**.

---

## 1. Entregas

| Entrega | Onde | Estado |
|---|---|---|
| Relatório final **PIBITI** | `relatorio_final_2026/` (`main.tex`, `main.pdf`) | Entregue. Correções de integridade de 30/08 integradas (3 citações com autoria fabricada corrigidas, identificação PIBIC/PROPESP, Revisão Bibliográfica). PDF recompilado no fechamento com a A-esquerda reproduzida (`KB-G08`): 32 páginas, só esse parágrafo mudou |
| Relatório final **PIBIC/UFAM** | `relatorio_final/` (`relatorio_final.pdf`, `Makefile` reprodutível) | Entregue (25/08) |
| Banner e resumo expandido **CONIC 25/26** | `banner_conic/`, `resumo_expandido_conic/` | Entregues (17/11), com o QR apontando para o resumo público |
| Artigo | `artigo/` | Entregue. Capítulo 4 religado a dados medidos (ver raia D do KANBAN) |
| Verificação ilimitada **IC3/PDR** | `ic3/`, `ic3/validacao/relatorio/main.pdf` | Entregue (22/10) |
| Auditoria formal **Qwen 3.x** e *Formal Weight Sanitizer* (Entregas I–IV) | `../llm_verification/` | Entregue (12/11). As afirmações da Entrega IV ("100% seguro", "erradicadas") foram contestadas pela banca; o texto revisado está em `weight_sanitizer_eval/RELATORIO_REVISADO.md`, e o `.tex` original fica como registro histórico |
| Kit de avaliação da Entrega IV | `weight_sanitizer_eval/` | Pronto, com a configuração real do Qwen 3.8 27B. **Não executado nas GPUs** (seção 4) |
| Evidências canônicas | `evidencias/final_2026/` | Atualizadas no fechamento (A-esquerda) |

## 2. Integração das branches (o que entrou na `main`)

A `main` já continha o `master` mais a auditoria do Qwen (`8632b65c5`). Foram
integradas, em ordem cronológica e com `--no-ff` (cada branch identificável no histórico):

| Branch | Conteúdo | Verificação antes de integrar |
|---|---|---|
| `claude/analyze-pibic-code-KfVX4` (06/2026) | estado completo do contraexemplo da Property A-esquerda | **Reexecutado com o ESBMC** antes de entrar (seção 3): a auditoria de agosto o dava como não reproduzível |
| `claude/claude-md-docs-tn58z3` (08/2026) | `CLAUDE.md`, guia do repositório | conteúdo válido; a seção `pibic/` foi atualizada no fechamento |
| `claude/pibic-ufam-relatorio-final-4tppvj` (08/2026) | relatório final PIBIC | pasta nova, sem sobreposição |
| `claude/pibit-final-report-localize-cu43rx` (08/2026) | correções de integridade do relatório PIBITI | merge limpo sobre a versão da `main` |
| `ccr-c1d00358-3i8yec` (11/2026) | banner e resumo CONIC | pastas novas |
| `ccr-a9e46a7d-hokt57` (11/2026) | kit de avaliação do Weight Sanitizer | 1 conflito trivial em `pibic/.gitignore`, resolvido mantendo os dois lados |

Antes de cada merge, `git cherry` confirmou que nenhum desses commits já estava na
`main` com outro hash, e `git merge-tree` confirmou a ausência de conflitos.

**Ficaram de fora, de propósito:**

| O quê | Por quê |
|---|---|
| **69 branches do upstream ESBMC** (2013–2022, `simp_LLVM`, `cheri-c`, `jimple_frontend`, …) | São branches de desenvolvimento do ESBMC original, cada uma com 8–19 mil commits do compilador. Não são deste projeto, e juntá-las destruiria a árvore |
| `gh-pages` | Artefato de deploy do site, que vive em branch própria por design do GitHub Pages |
| `master` | Está **atrás** da `main` (é ancestral dela). Atenção: no GitHub, o branch padrão ainda é o `master`. Para a `main` ser o que aparece ao abrir o repositório, troque o branch padrão em *Settings → Branches* |

## 3. Verificado no fechamento (executado, com log)

| O quê | Resultado | Evidência |
|---|---|---|
| **Property A-esquerda** (pendência aberta da auditoria de 08/2026) | Estado Q8.8 `(-102, 1241, -27, -187)`: `assert(z >= 0)` **SUCCESSFUL**, `assert(z < 0)` **FAILED**, logo a violação foi confirmada e o harness discrimina. O controle da A-direita reproduziu o resultado da auditoria | `evidencias/final_2026/scripts/canonical_a_left_replay.py`, `outputs/a_left_replay.json`, `logs/property_a_left_*` |
| Coleta da suíte pytest na `main` integrada | 67 testes coletados, sem erro (no `master`, `test_cartpole_properties.py` falhava na coleta; a `main` já tinha corrigido) | `pytest tests/ --collect-only` |
| Suíte completa | **67/67 passaram** (seção 3.1) | `pytest tests/` |
| Kit de avaliação | 19 testes, com parsers fixados contra logs reais do llama.cpp b12800 | `tests/test_weight_sanitizer_eval.py`, `tests/fixtures/fws/` |
| `gpu/setup_gpu.sh` do zero (`FWS_CPU_ONLY=1`) | saída 0: clone, build, venv, 5 conjuntos de dados com SHA-256, `env.sh` | `weight_sanitizer_eval/gpu/README_GPU.md §6` |
| Build CUDA do setup (`-DGGML_CUDA=ON`, sm_89) com CUDA 12.0 do Ubuntu | compilou sem erro; **152 cubins, todos `sm_89`** (`cuobjdump`); sem placa responde `no CUDA-capable device` | `weight_sanitizer_eval/gpu/README_GPU.md §6` |
| `gpu/smoke_gpu.sh` em autoteste sem GPU | as 7 checagens de GPU **falham como devem**; as 7 outras passam (campanha completa, lm-eval nas 7 variantes, portas 8080/8081) | idem |

### 3.1 Suíte completa

`pytest tests/ -q` na árvore integrada (`main` mais as 6 branches), com o ESBMC
6.8.0 embarcado: **67 passed in 763.94s (0:12:43)**, código de saída 0. A suíte
inclui as verificações formais longas (PID, cart-pole, FFN). Depois dessa rodada,
o arquivo do kit ganhou 2 testes da configuração real do Qwen 3.8 27B
(`test_weight_sanitizer_eval.py`: 21/21 passam), e o total coletado passa a 69.

## 4. Pendências

| ID | O quê | Bloqueio |
|---|---|---|
| `KB-G06` → `KB-G04` | Rodar `./gpu/smoke_gpu.sh` e depois a campanha com o Qwen 3.8 27B nas 2× RTX 2000 Ada | precisa da máquina com as GPUs. Coordenadas, prompts e template já estão prontos (`weight_sanitizer_eval/README.md`, "Alvo real") |
| `KB-G05` | Clipagem pré-RMS no kernel (variantes M2/M3/M9) | não está no GGUF; exige alterar o llama.cpp |
| CI | O GitHub Actions não executa nenhum workflow no repositório desde 24/10/2026 | verificar se o Actions está habilitado em *Settings → Actions* |
| Backlog geral | 11 tarefas `todo` e 1 `blocked` das 60 do KANBAN (48 `done`) | detalhadas em `KANBAN.md` |

## 5. Como retomar

```bash
git clone --recurse-submodules <url> && cd esbmc/pibic
python -m pip install -r requirements.txt
pytest tests/ -v                                      # suíte do projeto

# campanha da Entrega IV, na máquina com as 2 GPUs
cd weight_sanitizer_eval
./gpu/setup_gpu.sh && source ~/fws/env.sh
./gpu/smoke_gpu.sh                                    # precisa de 14 PASS, 0 FAIL
cp config/patches.qwen38_27b.json config/patches.json
cp config/variants.qwen38_27b.json config/variants.json
MODEL=$(ollama show qwen3.8:27b --modelfile | awk '/^FROM/{print $2}')
python -m fws.preflight "$MODEL" --text "$FWS_WIKI"
FWS_CHUNKS=200 FWS_MC_N=2000 ./run_campaign.sh "$MODEL"
```
