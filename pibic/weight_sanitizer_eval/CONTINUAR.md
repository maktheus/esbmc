# Como continuar — revisões pedidas pelo professor (01/12/2026)

Documento de retomada para terminar o trabalho em outra máquina. Estado verificado em 01/12/2026.

## O que o professor pediu (Classroom PGENE601, comentários particulares de 27/11/2026)

| Entrega | Pedido | Situação | Onde está |
|---|---|---|---|
| I | cota de Lipschitz válida (atenção, FFN, softmax) | **feito**: IBP por todas as subcamadas; vácua a partir de 2 camadas | `llm_verification/revisao_entrega1/` |
| I | mesmo modelo em Q4 e em Q8 | **feito** | idem, seção 2.1 |
| I | descrever o ciclo P = 3 | **feito**: eco induzido pelo prompt, termina em EOS | idem, seção 2.2 |
| I | ligação com sistemas ciber-físicos | **feito**: supervisor de válvula, 33 estados | idem, seção 3 |
| I | tirar "comprovando" e "inviolabilidade" | **feito**: tabela de substituição | idem, seção 2.3 |
| IV | PPL e acurácia antes e depois dos patches | **feito** para M0, M1, M4, M5, M8 | `RESULTADOS_JABIL.md` |
| IV | respostas reais nos prompts | **feito** para M0, M6, M7, M1, M4, M5, M8 | idem, seção 2 |
| IV | trocar "100% seguro"/"erradicadas" | **feito**: tabela da seção 4 | idem |
| IV (extra) | clipagem pré-RMS: M2, M3, M9 | **em andamento** (abaixo) | `gpu/jabil/llama_b12800_qwen35_clip.patch` |

Falta ainda passar esses resultados para os `.tex` das entregas (não foi feito).

## Disciplina PGENE601 (Classroom, lido em 01/12/2026)

- **Apresentação final: 01/12/2026, 17:15–17:30** (grupo Rogenis, Marcos e Mateus). Deck pronto em
  `pibic/apresentacao/deck_final/` (publicado como artifact “Reparo formal de pesos em LLMs: o que foi medido”).
- **Artigo do projeto: prazo 06/12/2026.** Nota: tópico 0,5; contexto/problema/objetivos 1,5; métodos e ferramentas 3;
  implementação e experimentos 4; trabalhos relacionados e desafios 1.
- **Feedback geral de 24/11** (o deck já cobre os 5 itens; o artigo precisa cobrir também): (1) tabela comparando os
  trabalhos relacionados; (2) desafios em aberto; (3) diagrama da metodologia; (4) pseudocódigo com complexidade de
  tempo e espaço e argumento de corretude; (5) avaliação com configuração, objetivos, resultados e ameaças à validade.
- Guia do professor (`como-especificar-projeto-disciplina.pdf`, no Drive): objetivos com métrica, voz ativa/impessoal,
  sem adjetivos exagerados, sem frases que não se possam comprovar.
- **Vídeos das aulas: não verificados.** Os e-mails do Classroom só trazem “Saiba mais”; as gravações não aparecem no
  Drive acessível e o Classroom exige login no navegador. Há uma gravação em áudio de 22/09
  (`GMT20260922-200019_Recording.m4a`) e o chat de 08/09 no Drive, não transcritos.

## Pendência em andamento: clipagem pré-RMS (M2, M3, M9)

Definição (sanitizer original, `llm_verification/formal_weight_sanitizer_qwen38.py`, linha 76): |z_i| ≤ τ = 16
na **entrada** das três normas corrigidas pelo PATCH-01: `blk.7.post_attention_norm`, `blk.43.attn_k_norm`,
`blk.59.attn_q_norm`. O resíduo não é clipado, só a entrada da norma.

| Variante | Arquivo GGUF | Variáveis de ambiente |
|---|---|---|
| M2 (só clipagem) | `M0.gguf` | `FWS_CLIP_TAU=16 FWS_CLIP_SITES=7:post,43:k,59:q` |
| M3 (PATCH-01 completo) | variante `M1` | idem |
| M9 (tudo) | variante `M8` | idem |
| controle do build | `M0.gguf` | nenhuma (deve dar KL = 0 contra a referência) |

O patch `gpu/jabil/llama_b12800_qwen35_clip.patch` acrescenta `fws_clip()` em `src/models/qwen35.cpp` do llama.cpp
**b12800** (commit 47d6192fc). Sem as variáveis o grafo é idêntico ao original. Ainda **não foi compilado nem testado**.

### Passos

```bash
# 1. toolchain (Ubuntu/WSL; precisa de GPU NVIDIA visível em nvidia-smi)
apt-get install -y build-essential cmake nvidia-cuda-toolkit
# 2. código + patch
git clone --depth 1 --branch b12800 https://github.com/ggml-org/llama.cpp && cd llama.cpp
git apply <repo>/pibic/weight_sanitizer_eval/gpu/jabil/llama_b12800_qwen35_clip.patch
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 && cmake --build build -j --target llama-perplexity
# 3. modelos (máquina Jabil, ssh msuchoa_local@<IP>; IP muda por DHCP, era 10.56.36.64)
#    C:\Users\msuchoa_local\fws\variants\M0.gguf, ...M1.gguf, ...M8.gguf  (17,7 GB cada)
#    referência de KL: C:\Users\msuchoa_local\fws\runs\20261130-185909\M0.kld (5 GB)
# 4. medir (mesmos parâmetros da campanha: -ngl 52 -c 512 -b 512 --seed 0, 40 trechos, 400 tarefas)
B=build/bin/llama-perplexity; P="-ngl 52 -c 512 -b 512 --seed 0"
$B -m M0.gguf --kl-divergence --kl-divergence-base M0.kld $P > M0build.ppl.log 2>&1      # controle
export FWS_CLIP_TAU=16 FWS_CLIP_SITES=7:post,43:k,59:q
$B -m M0.gguf --kl-divergence --kl-divergence-base M0.kld $P > M2.ppl.log 2>&1
$B -m M0.gguf -f hellaswag_val_full.txt --hellaswag --hellaswag-tasks 400 $P > M2.hellaswag.log 2>&1
$B -m M0.gguf -f winogrande-debiased-eval.csv --winogrande --winogrande-tasks 400 $P > M2.winogrande.log 2>&1
$B -m M0.gguf -bf mmlu-validation.bin --multiple-choice --multiple-choice-tasks 400 $P > M2.mmlu.log 2>&1
# repetir com M1.gguf -> M3 e M8.gguf -> M9
# 5. copiar os logs para results/jabil/20261130-185909/ e rodar
python gpu/jabil/analyze_jabil.py results/jabil/20261130-185909
```

Os conjuntos de dados estão em `C:\Users\msuchoa_local\fws\data` na Jabil (SHA-256 em `results/jabil/20261130-185909/SHA256SUMS.txt`).


### Teste no Nimble-9B (01/12/2026, 14h, PC local, WSL + RTX 2000 Ada)

O patch foi compilado (llama.cpp b12800 + `llama_b12800_qwen35_clip.patch`, CUDA 12.4, sm_89) e testado no
Bespoke-Nimble-9B, que tem a mesma arquitetura `qwen35` do Qwen 3.8 27B (32 camadas, atenção completa em ℓ ≡ 3 mod 4).
Texto: documentação do site do ESBMC, 20 trechos de 512 tokens. Pontos clipados: `3:post,3:q,3:k,7:post,7:q,7:k,15:post,31:q`.
Script: `gpu/jabil/teste_clip_nimble.sh`. Logs: `results/clip_nimble/`.

| Configuração | PPL | PPL/base | KL média |
|---|---|---|---|
| referência | 3,2821 | — | — |
| patch desligado | 3,2821 | 1,0002 ± 0,0002 | 0,000000 |
| τ = 16 | 3,3147 | 1,0101 ± 0,0029 | 0,0154 |
| τ = 1 (controle positivo) | 5,5056 | 1,6778 ± 0,0292 | 0,5766 |

Leitura: desligado, o patch não altera o modelo; com τ = 16 a clipagem age e piora a perplexidade em ~1% nesses 8 pontos.
Isso **não** é o resultado de M2/M3/M9 (pontos e modelo diferentes), mas valida o patch para a medição no 27B.

### Encerramento em 01/12/2026, 13h

A Jabil saiu da rede às 10h58 (sem resposta em 10.56.36.64 nem 10.56.36.72) e não voltou até 13h, prazo combinado
com o aluno. **M2, M3 e M9 ficam pendentes.** A instalação do toolchain no WSL foi reiniciada e pode ter terminado;
confira com `which nvcc gcc cmake`.

### Estado desta máquina (PC local) quando a sessão caiu

- WSL Ubuntu (usuário padrão root): `apt-get install` foi interrompido; **nvcc/gcc/cmake não estão instalados**.
  Rodar `dpkg --configure -a` antes de reinstalar.
- `/root/fws/llama.cpp` (b12800) já tem o patch aplicado; `/root/fws/models/M0.gguf` é uma cópia **incompleta**
  (8,7 de 17,7 GB): apagar e copiar de novo.
- Disco C: com ~36 GB livres: copiar um modelo por vez.

## Armadilhas já encontradas

- Na Jabil, tarefas agendadas rodam como `msuchoa_local` e não leem a pasta do Administrador (blobs do Ollama, Python do
  venv). Por isso existe `variants\M0.gguf` e os scripts usam o Python do WindowsApps.
- Logs gerados com `*>` no PowerShell 5 saem em UTF-16 e com "±" corrompido; `analyze_jabil.py` já trata.
- PowerShell 5 remove aspas internas de JSON passado a executáveis: usar `\"` (ver `prompts_jabil.ps1`).
- `reasoning_effort="none"` e o template do PATCH-04 lançam exceção no template do modelo; o desligamento suportado é
  `enable_thinking=false`.
- Antes de qualquer campanha, descarregar o modelo do Ollama da Jabil (`keep_alive: 0`) e recarregar no fim
  (`keep_alive: -1`): ele é usado pelo chat remoto.
