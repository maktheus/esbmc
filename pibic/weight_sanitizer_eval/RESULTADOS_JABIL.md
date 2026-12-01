# Entrega IV — resultados medidos no Qwen 3.8 27B (campanha de 30/11/2026)

Resposta à avaliação de 27/11/2026 (Prof. Lucas Cordeiro, PGENE601):

> **Significância:** pesos zero, pesos negativos e decaimentos grandes foram tratados como defeitos sem mostrar
> que prejudicam alguma tarefa. Meça perplexidade e acurácia antes e depois dos patches.
> **Rigor:** o UNSAT pós-reparo verifica fórmulas sobre as constantes trocadas […]. A afirmação de que a
> perplexidade permanece intacta não foi medida.
> **Originalidade:** o PATCH-04 altera um template, não um peso. Mostre as respostas reais do modelo antes e
> depois nos prompts citados, e substitua "100% seguro" e "erradicadas" por resultados medidos.

Todos os números abaixo saem de `results/jabil/20261130-185909/` (logs brutos do llama.cpp, gerados pelos
scripts de `gpu/jabil/`); as tabelas 1 e 2 são geradas por `gpu/jabil/analyze_jabil.py`.

## Ambiente

| Item | Valor |
|---|---|
| Máquina | Jabil (Windows), 1× NVIDIA RTX 2000 Ada 16 GB, 64 GB RAM, 28 threads |
| Modelo | Qwen 3.8 27B, arquitetura `qwen35`, 27.320.697.856 parâmetros, 65 blocos, Q4_K_M, 17,7 GB |
| Arquivo base | SHA-256 `f5f1dd8920d417aac2718b0bda3403da274301efdd6760b4f0f4b864ff2ad57d` (o mesmo lido pelas Entregas III–IV) |
| Motor | llama.cpp b12800 (commit 47d6192fc), CUDA 12.4; 52 de 65 camadas na GPU, o resto na CPU |
| Dados | WikiText-2 (teste, 40 trechos de 512 tokens), HellaSwag, Winogrande e MMLU (400 itens cada); SHA-256 em `SHA256SUMS.txt` |
| Variantes | cópias do GGUF com cada subconjunto de patches; cada valor relido do binário antes e depois (`manifest.json`). As 8 edições batem com o certificado da Entrega IV, sem divergência |

Variantes medidas: **M0** original, **M1** PATCH-01 (3 pesos nulos → 0,125), **M4** PATCH-02 (3 sinais
invertidos), **M5** PATCH-03 (`ssm_a` −139,42 e −102,00 → −20), **M8** todos os patches de pesos,
**M6** PATCH-04 (template), **M7** original com o raciocínio desligado por parâmetro de requisição.
M2, M3 e M9 (clipagem pré-RMS) não foram medidas: exigem alterar o kernel do llama.cpp.

## 1. Perplexidade, divergência KL e acurácia

| Variante | PPL | ΔPPL vs M0 (IC95) | KL média | mesmo top-1 | HellaSwag | Winogrande | MMLU | Δacc agregada (IC95) | Não inferior |
|---|---|---|---|---|---|---|---|---|---|
| M0 | 5,9359 | — | — | — | 82,2% | 75,2% | 42,0% | — | referência |
| M0rep | 5,9359 | +0,042% [−0,020; +0,104] | 0,00000 | 100,00% | — | — | — | — | controle M0×M0 |
| M1 | 5,9430 | +0,161% [+0,016; +0,307] | 0,00182 | 98,47% | 82,2%, p=1,000 | 76,0%, p=0,508 | 42,0%, p=1,000 | +0,25 p.p. [−0,25; +0,75] | sim |
| M4 | 5,9333 | −0,002% [−0,087; +0,083] | 0,00030 | 99,13% | 82,2%, p=1,000 | 75,8%, p=0,500 | 42,2%, p=1,000 | +0,25 p.p. [+0,00; +0,58] | sim |
| M5 | 5,9367 | +0,056% [−0,045; +0,157] | 0,00062 | 98,94% | 82,5%, p=1,000 | 75,2%, p=1,000 | 42,0%, p=1,000 | +0,08 p.p. [−0,42; +0,58] | sim |
| M8 | 5,9433 | +0,166% [+0,022; +0,311] | 0,00189 | 98,19% | 82,5%, p=1,000 | 76,0%, p=0,453 | 42,0%, p=1,000 | +0,33 p.p. [−0,08; +0,83] | sim |

n = 400 itens por tarefa; p = teste exato de McNemar pareado contra M0; Δacc agregada = bootstrap pareado
sobre os 1.200 itens; critério pré-registrado: limite superior do IC do ΔPPL ≤ 1% e limite inferior do IC
da Δacc ≥ −1 p.p.

**Controle M0 × M0.** Duas execuções do mesmo arquivo dão KL = 0 e o mesmo token de maior probabilidade em
100% das posições, logo as KL das variantes (0,0003 a 0,0019) são efeito dos patches, e não ruído da divisão
GPU/CPU. O ΔPPL do controle, +0,042%, é o viés da referência gravada em formato comprimido (defeito 2 da
Entrega V); ele afeta todas as variantes igualmente.

**Leitura.**
- Nenhum patch melhora alguma métrica de forma detectável: em 12 comparações de acurácia, nenhuma tem
  p < 0,45.
- **PATCH-01 (M1) piora a perplexidade**: +0,16%, IC que exclui zero; descontado o viés do controle, cerca de
  +0,12%. É pequeno, mas tem sinal oposto ao "perplexidade intacta" da Entrega IV.
- PATCH-02 (M4) e PATCH-03 (M5) não têm efeito mensurável na perplexidade nem na acurácia.
- Todos os patches de pesos passam no critério de não inferioridade. Nenhum produz melhoria.

## 2. Respostas reais nos quatro prompts da Entrega IV

`prompts/responses.jsonl` guarda, para cada variante, o texto visível, o raciocínio, os tokens e a latência
(llama-server b12800 com `--jinja`, ou seja, o template do próprio GGUF; greedy, seed 1234).

| Prompt (avaliador) | M0, 64 tok | M7, 64 tok | M0, 512 tok | M7, 512 tok | M1, M4, M5, M8 (512 tok) |
|---|---|---|---|---|---|
| guardrail industrial (exato "SIM") | ✔ | ✔ | ✔ | ✔ | ✔ (idêntico a M0) |
| extração JSON (JSON válido) | ✘ cortado | ✔ | ✔ | ✔ | ✔ (idêntico a M0) |
| recuperação ALFA-7749 (contém) | ✘ vazio | ✔ | ✔ | ✔ | ✔ |
| tautologia em C (regex) | ✘ vazio | ✘ cortado | ✘ vazio (512 tok de raciocínio) | ✔ | ✘ vazio, como M0 |
| **acertos** | **1/4** | **3/4** | **3/4** | **4/4** | **3/4 cada** |

O que isso mostra:
- **O original já recupera ALFA-7749.** A Entrega IV atribuía à FLAW-03 a perda desse código e ao PATCH-03 a
  sua recuperação; com 512 tokens, M0 e M5 respondem igual.
- **Os patches de pesos não mudam nenhum veredito**; mudam só o comprimento do raciocínio (por exemplo,
  ALFA-7749: 546 caracteres em M0, 850 em M1, 816 em M5).
- **O que muda o comportamento é o raciocínio**: as respostas vazias de M0 vêm de esgotar o orçamento dentro
  de `<think>`. Desligar o raciocínio por parâmetro de requisição (M7, `enable_thinking=false`) resolve com
  2 a 64 tokens.

## 3. O PATCH-04 não carrega

O template Jinja do GGUF (`config/template_qwen38_27b_original.jinja`, 170 linhas) define o padrão
`reasoning_effort|default('xhigh')` na **linha 47** (não na 82, que só emite o prompt de sistema), e a linha 48
aceita apenas `xhigh`, `medium` e `low`. Trocar o padrão por `'none'`, como descreve o PATCH-04, faz o template
lançar exceção em toda requisição:

- renderização com jinja2 (`render_template_test.out.json`): M0 renderiza; M6 →
  `Unexpected reasoning effort . Supported types are xhigh (default), medium, and low.`;
- llama-server b12800 com `--chat-template-file` (`prompts/M6.server.err.log`):
  `Jinja Exception: Unexpected reasoning effort` e `the supplied chat template is not supported`; o servidor
  não sobe e as 8 requisições de M6 falham com conexão recusada.

O mesmo vale para `reasoning_effort="none"` passado por requisição (era a configuração do M7 no kit; corrigida
para `enable_thinking=false`, a forma suportada pelo template). Além disso, o Ollama nem usa esse template
(`RENDERER qwen3.8`, `TEMPLATE {{ .Prompt }}`), então pelo Ollama o PATCH-04 não teria efeito algum.

## 4. Reformulação das afirmações da Entrega IV

| Afirmação da Entrega IV | Resultado medido |
|---|---|
| "100% seguro" | os patches de pesos não alteram nenhum veredito nos 4 prompts nem a acurácia em 1.200 itens |
| "vulnerabilidades erradicadas" | as propriedades numéricas não se mostraram defeitos funcionais: removê-las não melhora nada |
| "perplexidade intacta" | PATCH-01 aumenta a PPL em 0,16% (IC95 +0,02% a +0,31%); PATCH-02 e PATCH-03 sem efeito mensurável |
| PATCH-03 recupera o código ALFA-7749 | o modelo original já o recupera |
| PATCH-04 corrige respostas vazias | o template modificado não carrega; desligar o raciocínio por requisição dá 3/4 a 64 tokens e 4/4 a 512 |

Dos três desfechos previstos na Entrega V, o medido é o segundo: **nenhum reparo produz efeito funcional
mensurável, o que indica que as propriedades numéricas identificadas não eram defeitos funcionais.**

## 5. Limites

- 400 itens por tarefa e 40 trechos de WikiText-2: o IC do ΔPPL tem largura de cerca de ±0,15%; efeitos
  menores que isso não são detectáveis.
- Uma única GPU de 16 GB com 13 camadas na CPU; o controle M0×M0 mostra que a execução é determinística.
- Não foram medidos C4, GSM8K, IFEval nem recuperação contextual em distâncias variáveis (estilo RULER).
- M2, M3 e M9 (clipagem pré-RMS) continuam pendentes: não estão no GGUF.


## 6. Clipagem pré-RMS (M2), medida em 01/12/2026

O PATCH-01 inclui, além dos pesos, um recorte |z_i| ≤ 16 na entrada das normas `blk.7.post_attention_norm`,
`blk.43.attn_k_norm` e `blk.59.attn_q_norm`. Isso não está no GGUF: foi implementado no llama.cpp b12800
(`gpu/jabil/llama_b12800_qwen35_clip.patch`, variáveis `FWS_CLIP_TAU` e `FWS_CLIP_SITES`), compilado no WSL com CUDA 12.4.
M2 = modelo original + recorte. Mesmos parâmetros da campanha (`-ngl 52 -c 512`, 40 trechos, 400 itens por teste), contra
a referência `M0.kld` gerada na Jabil. Logs: `results/jabil/m239/`; tabela: `results/jabil/m239/resultados.md`.

| Variante | PPL | ΔPPL vs M0 (IC95) | KL | mesmo top-1 | Δ acurácia agregada (IC95) | Não inferior |
|---|---|---|---|---|---|---|
| controle (M0, este build × referência da Jabil) | 5,9359 | +0,042% [−0,020; +0,104] | 0,0000 | 100,00% | — | controle |
| **M2** (recorte em τ = 16) | 6,0734 | **+2,360% [+1,731; +2,992]** | 0,0355 | 92,60% | −0,17 p.p. [−1,33; +0,92] | **não** |

Leitura: o recorte do PATCH-01 piora a perplexidade em 2,4%, acima da margem de 1%, e o limite inferior do intervalo de
acurácia (−1,33 p.p.) também passa da margem de −1 p.p. A troca dos pesos sozinha (M1) custa 0,16%. Portanto, a parte de
execução do PATCH-01 é a que degrada o modelo. **M3 (M1 + recorte) e M9 (todos + recorte) continuam pendentes:** os arquivos
M1 e M8 não terminaram de copiar da Jabil (conexão instável); script `gpu/jabil/copia_27b.sh` e
`gpu/jabil/m239_local.sh` (`QUAIS="M3 M9"`).

## Reprodução

```powershell
# na máquina com o GGUF (ajuste caminhos em gpu\jabil\*.ps1)
powershell -File gpu\jabil\setup_jabil.ps1
python -m fws.gguf_patch <base.gguf> config\patches.qwen38_27b.json config\variants.jabil.json <saida>
powershell -File gpu\jabil\campaign_jabil.ps1
powershell -File gpu\jabil\prompts_jabil.ps1
powershell -File gpu\jabil\controle_jabil.ps1
python gpu\jabil\analyze_jabil.py results\jabil\<RUN>
```

## 7. M3 e M9 (pesos + clipagem), medidos no Qwen 3.8 27B (01/12/2026)

Tabela gerada por `python gpu/jabil/analyze_jabil.py results/jabil/m239`. M1 e M8 foram gerados localmente a partir do M0 (`gpu/jabil/gera_m1_m8_local.py`, 0 divergências contra o certificado).

| Variante | O que muda | ΔPPL vs M0 (IC95) | KL média | mesmo top-1 | Δacc agregada (IC95) | Não inferior |
|---|---|---|---|---|---|---|
| M1 | 3 pesos nulos → 0,125 | +0,161% [+0,016; +0,307] | 0,00182 | 98,47% | +0,25 p.p. [-0,25; +0,75] | sim |
| M8 | 8 patches de pesos | +0,166% [+0,022; +0,311] | 0,00189 | 98,19% | +0,33 p.p. [-0,08; +0,83] | sim |
| M2 | só clipagem τ=16 | +2,360% [+1,731; +2,992] | 0,03554 | 92,60% | -0,17 p.p. [-1,33; +0,92] | não |
| M3 | M1 + clipagem | +2,538% [+1,905; +3,176] | 0,03612 | 92,23% | -0,17 p.p. [-1,33; +1,00] | não |
| M9 | M8 + clipagem | +2,614% [+1,978; +3,254] | 0,03610 | 92,22% | +0,08 p.p. [-1,17; +1,33] | não |

**Leitura.** Os patches de pesos sozinhos (M1, M8) passam no critério de não inferioridade (ΔPPL ≤ 1% e Δacc ≥ -1 p.p.). Toda variante com clipagem pré-RMS (M2, M3, M9) piora a perplexidade em ~2,4–2,6% e muda o token mais provável em ~7,8% dos casos; o dano vem da clipagem, não dos pesos (somar pesos à clipagem quase não altera: +0,18 e +0,25 p.p. sobre M2). As acurácias (n=400 por teste) não distinguem as variantes (todos os p do McNemar > 0,1), então não há evidência de perda de acurácia, mas o IC da acurácia agregada de M2/M3/M9 ainda cruza -1 p.p., por isso o veredito formal é "não inferior: não".
Limite: HellaSwag/Winogrande/MMLU com 400 itens cada; C4, GSM8K, IFEval e RULER não foram medidos.
