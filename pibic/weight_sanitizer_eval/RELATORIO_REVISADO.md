# Entrega Científica IV — texto revisado após avaliação

**Título proposto:** Formal Weight Sanitizer: Verificação Formal e Avaliação Experimental de
Intervenções Paramétricas Localizadas em Grandes Modelos de Linguagem sem Retreinamento

## 1. Resposta aos apontamentos

**Significância.** A versão anterior tratou pesos nulos (PATCH-01), contribuições negativas
(PATCH-02) e decaimentos elevados (PATCH-03) como defeitos sem demonstrar prejuízo funcional.
Todas essas configurações podem resultar legitimamente do treinamento. Esta revisão as
reclassifica como *propriedades numéricas candidatas*. Cada uma passa a ser testada por um
estudo de ablação (M0–M9), com perplexidade, divergência KL e acurácia medidas antes e depois.

**Rigor.** Os certificados UNSAT pós-reparo valiam por construção. Esta revisão explicita o
conteúdo de cada certificado por eliminação de quantificadores (Z3, tática `qe2`): a violação
de PATCH-01 existe se e somente se γ = 0; a de PATCH-02, se e somente se w < 0; a de PATCH-03,
se e somente se A < −95,897 (ε = 10⁻³⁰, Δ = 0,04502, T = 16). Os certificados atestam então a
transformação aplicada, não o comportamento do modelo. A afirmação de perplexidade intacta foi
removida até haver medição.

**Originalidade.** O PATCH-04 (`default('xhigh')` → `default('none')`) passa a ser classificado
como reparo de configuração de inferência e comparado com a alternativa convencional
(`think: false`, grupo M7). As respostas reais dos prompts das páginas 4 e 5 serão registradas
integralmente (resposta bruta, tokens de raciocínio e visíveis, latência, configuração), com
orçamentos de 16 a 512 tokens. O gráfico da página 7, que mostrava "64 tokens úteis", será
substituído por medições.

## 2. Reformulação das afirmações

| Antes | Depois |
|---|---|
| 100% seguro | Satisfaz as propriedades formais especificadas, sob as hipóteses listadas |
| Vulnerabilidades erradicadas | Contraexemplos insatisfatíveis sob as restrições adotadas |
| Perplexidade intacta | Perplexidade ainda não avaliada (será medida em WikiText-2 e C4) |
| Falhas intrínsecas | Propriedades numéricas potencialmente associadas a falhas |
| Exemplos reais comprovados | Casos de teste propostos (logs pendentes) |
| Certificação completa do modelo | Verificação formal localizada |

## 3. Novo achado técnico (PATCH-03)

Com Δ inferido dos próprios números do relatório (0,045017), a retenção original após 16 passos
é 2,44 × 10⁻⁴⁴ em aritmética real. Em precisão finita ela é um subnormal em fp32 (erro relativo
de aproximadamente 2,4%) e **exatamente zero em fp16 e bf16**. A justificativa do PATCH-03 deixa
de ser "a retenção é pequena" e passa a ser "a retenção é numericamente nula no formato do
kernel". O argumento só vale depois de confirmar três coisas: a precisão usada pelo kernel de
scan do llama.cpp, o Δ real em tempo de execução (Δ depende da entrada) e o efeito em tarefas
de recuperação variando a distância (`fws/needle.py`).

## 4. Hipóteses

- **H1:** Intervenções localizadas orientadas por métodos formais reduzem a incidência de falhas
  funcionais específicas, sem degradação estatisticamente relevante do desempenho global e sem
  retreinamento.
- **H0:** As intervenções não produzem melhoria funcional significativa ou introduzem degradação
  relevante.
- **Critério de não-inferioridade (pré-registrado):** o limite superior do IC 95% do aumento de
  PPL deve ficar ≤ 1%, e o limite inferior do IC 95% da variação de acurácia deve ficar ≥ −1 pp.
  Testes usados: bootstrap pareado e McNemar exato.

## 5. Conclusão revisada

Os resultados obtidos demonstram a viabilidade técnica de intervenções paramétricas localizadas,
sem retreinamento, orientadas por propriedades matemáticas formalizadas em SMT. Os operadores
propostos tornaram insatisfatíveis as quatro classes de contraexemplos consideradas, sob os
domínios e as restrições da modelagem formal. A eliminação de quantificadores mostra que, nas
três classes paramétricas, essa insatisfatibilidade equivale a uma condição sobre a própria
constante alterada. Os certificados comprovam a transformação, não seu efeito.

A satisfação dessas propriedades não implica, isoladamente, a eliminação de falhas funcionais
nem a preservação do desempenho global, pois pesos nulos, coeficientes negativos e decaimentos
elevados podem ser características legítimas do treinamento. Validar a abordagem exige os
experimentos de perplexidade, divergência KL, acurácia, recuperação contextual e conformidade
com instruções descritos no kit `weight_sanitizer_eval`, com ablação para isolar cada operador.

A contribuição desta etapa é um mecanismo de intervenção localizada associado à verificação
formal de propriedades numéricas, cujos certificados declaram o próprio alcance. Ele serve de
base para investigar a relação causal entre propriedades paramétricas e falhas funcionais.

## 6. Limitações

- O GGUF do Qwen 3.8 27B e os logs de inferência não estão no repositório. Nenhum patch
  foi executado no modelo real e nenhuma PPL ou acurácia foi medida. O kit foi ensaiado
  de ponta a ponta num modelo de 15M (ver `gpu/README_GPU.md`).
- As coordenadas dos patches e os 4 prompts textuais foram extraídos do sanitizer
  original e do relatório da Entrega IV (`llm_verification/`). O Exemplo Real 4
  (FLAW-01, pico de ativação injetado por embedding) não é reproduzível por prompt de
  texto e fica fora da suíte.
- A clipagem pré-RMS exige modificar o motor de inferência. Até isso existir, as variantes
  M2, M3 e M9 ficam registradas como não executadas.
