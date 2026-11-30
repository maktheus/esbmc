# Runbook — 2× RTX 2000 Ada (16 GB)

Do zero até o `RESUMO.md`. Tudo foi ensaiado de ponta a ponta em CPU com o
llama.cpp **b12800** e um modelo Llama de 15M (seção "O que o ensaio pegou").
O que **não** foi ensaiado aqui: CUDA e a máquina real (veja o fim).

## 0. Hardware e o que ele permite

| | RTX 2000 Ada |
|---|---|
| VRAM | 16 GB GDDR6 por placa, **sem NVLink** |
| Arquitetura | Ada Lovelace, compute capability **8.9** (`sm_89`) |
| Consequência | Sem NVLink, dividir tensores entre placas custa PCIe por token. Só o split **por camada** compensa |

`fws.vram` escolhe o modo a partir do GGUF:

| Modo | Quando | Como roda |
|---|---|---|
| `parallel` | o modelo + KV + buffers cabem em 1 placa | **duas variantes ao mesmo tempo**, uma por GPU (`CUDA_VISIBLE_DEVICES`) — ~2× mais rápido |
| `split` | não cabe em 1, cabe em 2 | uma variante por vez, `--split-mode layer --tensor-split 1,1` |
| `does_not_fit` | não cabe nem em 2 | o preflight bloqueia. Use quantização menor ou contexto menor |

Ordem de grandeza (pesos + KV f16 com contexto 16k + ~1,4 GB de buffers):
um 8B em Q8_0 (~8,5 GB) roda em `parallel`; um 8B em F16 (~16 GB) roda em `split`.

## 1. Instalação (uma vez)

```bash
cd pibic/weight_sanitizer_eval
./gpu/setup_gpu.sh               # ~15-30 min: compila o llama.cpp com CUDA sm_89
source ~/fws/env.sh
```

Rede necessária: `github.com` (clone), `huggingface.co` (os dados **e** a interface web
do `llama-server`, que o próprio build do b12800 baixa durante a compilação),
`raw.githubusercontent.com` (HellaSwag) e PyPI.

O setup fixa `LLAMA_TAG=b12800`, porque trocar de versão muda os kernels e a PPL.
Ele instala o gguf-py **da mesma versão** e baixa WikiText-2, C4 (2000 docs),
HellaSwag, Winogrande e MMLU, com SHA-256 em `~/fws/data/SHA256SUMS`.
Ao final ele roda `llama-server --list-devices` e avisa se `CUDA1` não aparecer.

## 1b. Smoke test nas GPUs (~10 min, obrigatório)

```bash
./gpu/smoke_gpu.sh
```

Roda a **mesma** campanha do ensaio em CPU, agora em CUDA, com um Llama de 15M que
tem os valores do relatório plantados (`gpu/make_fake_model.py`). Ele verifica o que
o ensaio em CPU não podia verificar:

| Checagem | Falha significa |
|---|---|
| `nvidia-smi` vê 2 GPUs; `llama.cpp` vê `CUDA0` e `CUDA1` | driver, ou build sem `-DGGML_CUDA=ON` |
| `offloaded N/N layers to GPU` em cada placa | o binário roda, mas em CPU |
| PPL **idêntica** na GPU 0 e na GPU 1 | não compare variantes entre placas: use `FWS_GPUS=0` |
| `--split-mode layer --tensor-split 1,1` roda e aloca em `CUDA1` | o modo `split` (modelos > 16 GB) não funcionaria |
| campanha inteira sai 0; PPL/KL, múltipla escolha, prompts e lm-eval sem falha | algum componente quebrou em CUDA |

Ele sai com 0 só se tudo passar. Os números de PPL e acurácia desse modelo não
significam nada: o que o teste verifica é o encanamento.

## 2. Preparar o modelo e os patches

O alvo é o **Qwen 3.8 27B** do sanitizer original (`llm_verification/`), e a
configuração dele já vem pronta:

1. Localize o GGUF: `ollama show qwen3.8:27b --modelfile | grep ^FROM`.
   Os alvos dos patches (normas e `ssm_a`) ficam em F32 mesmo em GGUF quantizado,
   então os patches se aplicam direto nesse arquivo. Se algum tensor alvo vier
   quantizado, o preflight bloqueia e pede o fluxo F16 → patch → `llama-quantize`
   igual para todas as variantes.
2. `cp config/patches.qwen38_27b.json config/patches.json` e
   `cp config/variants.qwen38_27b.json config/variants.json`. As 8 coordenadas e os
   valores esperados vêm do `certificado_reparo_formal_qwen38_27b.json`, e o preflight
   **bloqueia** se o seu binário não tiver exatamente esses valores.
3. Os prompts exatos do relatório da Entrega IV já estão em `prompts/suite.jsonl`.
4. O template original lê `reasoning_effort` (linha 82). O M7 já passa
   `{"reasoning_effort": "none"}`, e o preflight confere isso contra o template do arquivo.
5. Defina o tamanho da amostra em `config/preregistration.json`
   (`FWS_CHUNKS`, `FWS_MC_N`, margens) e **faça o commit antes de rodar**.

## 3. Preflight

```bash
python -m fws.preflight MODELO-F16.gguf --text $FWS_WIKI --chunks 200
```

Ele bloqueia (código de saída 1) quando:
- os binários não estão no PATH, ou não há GPU;
- o modelo não cabe;
- falta disco para as variantes e o `.kld`;
- um tensor ou índice não existe, ou o valor no binário difere do relatório;
- o maior needle não cabe no contexto do servidor;
- o M7 passa um kwarg que o template não lê.

Ele avisa (sem bloquear) quando:
- a pré-registração não foi commitada;
- o contexto pedido passa do contexto de treino do modelo.

**O `.kld` é grande:** ele guarda o vocabulário inteiro por token avaliado.
Com vocabulário de 150k, o WikiText-2 completo em ctx 2048 passa de 40 GB.
O preflight estima e sugere `--chunks`.

## 4. Campanha

```bash
FWS_CHUNKS=200 FWS_MC_N=2000 ./run_campaign.sh MODELO-F16.gguf
```

| Etapa | GPU | Observação |
|---|---|---|
| Determinismo | as duas, em paralelo | M0 em cada placa, 4 chunks. As PPLs precisam ser **idênticas**; senão, rode com `FWS_GPUS=0` |
| PPL base (M0) | GPU 0 | grava o `.kld` de referência |
| PPL + KL das variantes | round-robin nas 2 | só variantes com pesos diferentes. M6/M7 = M0 por definição |
| Múltipla escolha | round-robin nas 2 | avaliador nativo, itens com semente fixa (pareável) |
| Prompts + needle + lm-eval | um `llama-server` por GPU (portas 8080/8081), `-np 1` | um slot só: sem batching entre requisições, saída reprodutível |
| `RESUMO.md` | — | só números lidos dos artefatos |

Variáveis principais: `FWS_GPUS="0 1"`, `FWS_CTX=2048`, `FWS_SERVER_CTX=16384`,
`FWS_NGL=99`, `FWS_NEEDLE_LENGTHS=4,16,64,256`, `FWS_LMEVAL_TASKS=gsm8k,ifeval`,
`FWS_SKIP_LMEVAL=1`.

## 5. O que o ensaio pegou (e já está corrigido)

| # | Defeito | Consequência nas GPUs | Correção |
|---|---|---|---|
| 1 | O modo `--kl-divergence` **não imprime** "Final estimate" | `ppl = None` em todas as variantes | parser lê `Mean PPL(Q)` e `Mean ln(PPL(Q)/PPL(base))` (formato medido) |
| 2 | A referência relida do `.kld` (uint16) tem viés: −0,46% no modelo saudável, −3,34% no degradado | ΔPPL falso de +3,45% num patch de +0,001%. Com margem de 1%, um falso "piorou" | Δ contra a PPL **exata** do M0; viés publicado em coluna própria |
| 3 | `lm-eval local-completions` contra o llama-server cai em `tokenizer=None` → `ctxlen=1` | MMLU e HellaSwag calculados na fatia errada dos logprobs, sem erro | múltipla escolha pelo avaliador nativo; lm-eval só para geração (`local-chat-completions`) |
| 4 | `enable_thinking:false` **não** desliga o raciocínio num template que lê `reasoning_effort` | M7 mediria o modelo *com* raciocínio | `template_kwargs` explícito, e o preflight confere contra o template |
| 5 | Needle de 1024 blocos ≈ 41k tokens (medido: 40,1 tokens/bloco) > contexto de 8k | todo caso longo vira HTTP 400 | padrão 4..256 blocos, servidor com 16k, checagem no preflight |
| 6 | HTTP 400 era contado como "resposta vazia" | erro de infraestrutura confundido com comportamento do modelo | coluna `Erros`, e o item sai do pareamento |
| 7 | `curl … \| head` com `pipefail` | o setup morria ao baixar o C4 | download em streaming no Python |
| 8 | `local i=$1 port=$((8080 + i))`: o bash expande a aritmética antes do `i` local existir | porta calculada com o `i` de um laço anterior; dois workers podiam dividir um servidor e avaliar uma variante com os pesos de outra | `local` em duas linhas (reproduzido: devolvia 8081 para o worker 0) |
| 9 | logs em modo append + `FWS_OUT` reaproveitado | falhas de uma rodada antiga aparecendo na nova | `run_campaign.sh` recusa pasta não vazia; o smoke limpa a própria |

## 6. Estado da verificação

**Executado de verdade neste ambiente (sem GPU):**
`setup_gpu.sh` do zero com `FWS_CPU_ONLY=1` (saída 0: clone b12800, build, venv com
gguf-py e lm-eval 0.4.13, 5 conjuntos de dados com SHA-256, `env.sh`), e depois
`FWS_SMOKE_CPU=1 ./gpu/smoke_gpu.sh` sobre esse ambiente. Resultado: as 7 checagens
que dependem de GPU **falharam, como deveriam**, e as 7 outras passaram, incluindo a
campanha completa, o lm-eval nas 7 variantes executáveis e a divisão 8080/8081.

**Build CUDA verificado (sem GPU):** com o `nvidia-cuda-toolkit` 12.0.140 do Ubuntu 24.04,
o passo 2 do setup (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`, llama.cpp b12800)
compilou sem erro. `libggml-cuda.so` liga com `libcudart`/`libcublas`/`libcuda`, e o
`cuobjdump` mostra **152 cubins, todos `sm_89`**, mais PTX `sm_89`. Sem placa, o binário
responde `no CUDA-capable device is detected`, que é o comportamento correto. Requisito
que isso implica: um **driver NVIDIA ≥ 525**, o mínimo para o runtime CUDA 12.0.

**Só a sua máquina pode fechar** (`./gpu/smoke_gpu.sh` faz isso em ~10 min):

- **`--list-devices` com as duas placas** (o build CUDA em si já foi verificado acima).
- **Determinismo entre GPUs** em CUDA. O ensaio em CPU deu PPLs idênticas;
  o próprio script testa isso na máquina real.
- **lm-eval em escala:** só rodou com `--limit 2`; o conjunto completo, não.
- **Clipagem pré-RMS** (M2/M3/M9): exige alterar o kernel. Até lá essas variantes
  ficam em `skipped.txt` como NÃO EXECUTADAS.
