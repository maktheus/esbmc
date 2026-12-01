# Entrega II — o que falta (análise de 01/12/2026)

Entrega II: “Verificação Formal e Certificação Simbólica Integral da Família Qwen: Da Arquitetura Densa Qwen3-14B à
Topologia Híbrida Transformer/SSM do Qwen 3.8 27B” (`relatorio_2_foco_especial_qwen_14b_27b_integral.tex`, código
`verify_entire_qwen38_27b.py`). Não houve comentário do professor sobre ela, mas ela repete os problemas apontados
nas Entregas I e IV. Cada item abaixo cita a linha do código ou do relatório que o sustenta.

## 1. O G_total = 19,9533× não é uma cota de Lipschitz

`verify_entire_qwen38_27b.py`, linhas 94–97: `kappa_l = 0.035 * (an_mean + fn_mean) / 2.0`; `layer_gain = 1 + kappa_l`.
É a mesma construção da Entrega I, com o fator trocado de 0,05 para 0,035, ambos sem derivação. Só entram as médias
de duas normas por bloco; atenção, Gated DeltaNet, FFN e softmax ficam de fora. Na Entrega I, a mesma fórmula
resultou em 12,5× e a amplificação medida foi ≥ 801× em L∞ (`../revisao_entrega1/README.md`, seção 1). No 27B não
foi medida, mas não há razão para a fórmula valer aqui.

## 2. A “certificação das 248.320 saídas” não usa um estado do modelo

Linhas 158–160: o estado nominal é `h0 = w_safe/‖w_safe‖ + N(0; 0,008)` com `np.random.seed(42)`, ou seja, o vetor
de pesos do token seguro mais ruído, e não uma ativação produzida pelo modelo. Linhas 199–210: para cada token,
`eps* = (logit_seguro − logit_token) / ‖Δw‖₁ / G_total`. É uma razão em forma fechada (dualidade de Hölder) calculada
em numpy para todos os tokens; o Z3 só é chamado para o pior token (linhas ~300–330), sobre a mesma desigualdade linear.
Consequências:
- “certificação integral das 248.320 saídas” = 248.320 divisões sobre um vetor sintético;
- o UNSAT de 22,38 ms repete a aritmética (crítica do professor à Entrega I, item rigor);
- o ε* = 5,0010 × 10⁻⁴ herda o G_total inválido do item 1.

## 3. “Os 863 tensores livres de NaN/Inf” verifica duas médias por bloco

Linhas 85–91: `has_nan = isnan(an_mean) or isnan(fn_mean) or isinf(...)`, com `an_mean` e `fn_mean` as médias de
`attn_norm` e `post_attention_norm`. São 2 tensores F32 por bloco (130 no total), e só a média. Os tensores quantizados
(projeções, FFN, SSM) não são desquantizados nem inspecionados. A afirmação correta é: “as normas `attn_norm` e
`post_attention_norm` dos 65 blocos não têm média NaN ou Inf”.

## 4. A topologia do Qwen 3.8 27B está invertida

Relatório, linhas 126–130: “49 camadas de atenção softmax (ℓ ≢ 3 mod 4) e 16 camadas Mamba-2/Gated-DeltaNet
(ℓ ≡ 3 mod 4)”. As coordenadas que a própria Entrega III leu do GGUF (`relatorio_falhas_qwen38_27b_venv.json`) mostram
o contrário:

| Tensor | Blocos onde existe | ℓ mod 4 |
|---|---|---|
| `ssm_a` (parâmetro de SSM) | 2, 6, 12, 28, 44 | 2, 2, 0, 0, 0 |
| `attn_k_norm` / `attn_q_norm` (atenção) | 31, 43, 47, 59 | 3 |

Logo, as 16 camadas com ℓ ≡ 3 (mod 4) são de **atenção completa** e as 48 demais são **Gated DeltaNet**, mais o bloco
64 de predição de múltiplos tokens (tensores `nextn`, que o llama.cpp ignora). É o que dizem as Entregas III e V
(“48 Gated-DeltaNet + 16 atenção completa”). A Entrega II contradiz as duas.

## 5. Termos sem sustentação

| No relatório | Problema | Substituir por |
|---|---|---|
| “estritamente inviolável (UNSAT)” | o UNSAT vale para uma desigualdade linear sobre um estado sintético | “a desigualdade linear é insatisfatível sob a amplificação assumida” |
| “matematicamente inviolável” (linha 135) | idem | idem |
| “garantindo estabilidade exponencial assintótica no sentido de Lyapunov” (linha 166) | nenhuma função de Lyapunov é construída nem verificada | “os decaimentos `ssm_a` são negativos” (fato medido) |
| “Hurwitz-estáveis” | DeltaNet é recorrência discreta e com porta; Hurwitz é critério de tempo contínuo | “com decaimento negativo” |
| “paridade de 100% entre Btor2 e Z3” | as duas codificações resolvem a mesma desigualdade linear reduzida | “as duas codificações dão o mesmo veredito para a mesma desigualdade” |
| “provando por indução finita” (863 tensores) | é uma varredura de 65 blocos, não uma indução | “varredura dos 65 blocos” |

## 6. O que permanece válido

- A leitura do GGUF: 65 blocos, d = 5.120, vocabulário de 248.320, 27,32 bilhões de parâmetros (conferidos no Ollama
  da Jabil em 30/11/2026).
- A observação de que o Qwen3-14B tem QK-Norm.
- A redução de dimensão (CEGAR “dual-tail”) e a cota de overflow em BV64 como técnicas: são corretas para a
  desigualdade linear que resolvem. O problema é o que essa desigualdade representa (itens 1 e 2).

## 7. Para corrigir a Entrega II

1. Retirar G_total, ε* e a “certificação integral” como resultados, ou apresentá-los como heurísticos.
2. Corrigir a topologia (item 4) e a afirmação sobre NaN/Inf (item 3).
3. Se houver uma versão revisada, medir a amplificação no 27B com estados reais, como em
   `../revisao_entrega1/lipschitz_empirico.py`. Isso exige um forward `qwen35` (Gated DeltaNet), que ainda não existe
   no repositório.

## Entrega III, em uma linha

As quatro “falhas intrínsecas” são propriedades numéricas reais (os valores conferem byte a byte com o GGUF), mas a
campanha de 30/11 mostrou que removê-las não melhora o modelo: `../../pibic/weight_sanitizer_eval/RESULTADOS_JABIL.md`.
