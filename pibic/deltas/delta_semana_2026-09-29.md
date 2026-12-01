# Delta semanal — semana de 29/09 a 05/10/2026

**PGENE601/PPGINF554 · Matheus Serrão Uchôa · Orientador: Prof. Dr. Lucas Cordeiro**

> Documento escrito em 01/12/2026, a partir dos arquivos gerados naquela semana. A atividade do Classroom aberta em
> 29/09 não recebeu documento na época; o trabalho foi enviado em 06/10 como `main.pdf` (relatório de resultados
> do cart-pole com BMC e IC3/PDR). Todo número abaixo vem de um arquivo em `pibic/ic3/validacao/`, com data de
> modificação de 05/10/2026.

## Objetivo da semana

Validar o pipeline de verificação ilimitada do controlador neural do cart-pole (ator DDPG quantizado em Q8.8): o
modelo em hardware (Verilog → yosys → AIGER) precisa ser equivalente ao harness em C usado pelo ESBMC, e o
verificador IC3/PDR precisa encontrar defeitos quando eles existem.

## O que foi feito

| Atividade | Resultado | Evidência |
|---|---|---|
| Equivalência entre o circuito gerado e a referência (miter combinacional) | `sat -prove` do yosys com `\ok = 1`, saída 0 (9,7 milhões de variáveis, 28,9 milhões de cláusulas) | `miter.saida.txt`, `miter_*.v` |
| IC3/PDR (ABC) no modelo real `cl_ddpg16` (904.242 portas AND, 65 latches) | inconclusivo após 1.800 s, no quadro 2 | `real/run_pdr.stdout.txt` |
| Teste de mutação: 5 mutantes com defeito conhecido | 3 de 5 detectados: condição inicial de θ livre (quadro 1, 2,4 s), condição inicial de θ̇ livre (quadro 2, 5,9 s), controle desligado (quadro 77, 42,2 s); atuador invertido e limite apertado indecididos em 300 s | `mut/*.abc.out` |
| Escala: largura oculta H = 4, 8, 12 e 16 (o ator real é 4→24→24→1) | PDR, BMC (bmc3) e Spacer (Z3) sem decisão em 300 s para todas; o circuito cresce de 61 mil para 430 mil portas AND | `escala_*.saida.txt` |
| Spacer (Z3, nível de palavra) nos mutantes | indeciso em ~400 s para os 4 mutantes testados | `spacer_mutantes.saida.txt` |
| Relatório do projeto | introdução, correlatos, método e resultados em LaTeX | `relatorio/parts/*.tex` → `main.pdf` (06/10) |

## Leitura

- A tradução para hardware está correta: o miter prova que o circuito e a referência calculam a mesma coisa.
- O IC3 detecta defeitos que se manifestam em poucos passos (3 de 5 mutantes) e não fecha a prova no modelo real
  em 30 minutos. O gargalo é o tamanho do circuito: a multiplicação em ponto fixo da rede gera centenas de milhares
  de portas, e mesmo a rede de 4 neurônios fica indecidida.

## Próximos passos (como planejado na época)

1. Abstrair a rede (intervalos ou lemas por neurônio) para reduzir o circuito antes do PDR.
2. Separar a prova da ativação TANH em um lema próprio (feito depois, em 22/10: prova modular da TANH).
3. Comparar com o BMC do ESBMC no mesmo harness (feito em 22/10: benchmark Z3 × ESBMC em 28 núcleos).
