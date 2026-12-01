/* Tanque em malha fechada: planta + sensor + LLM arbitrario + escudo + valvula com atraso.
 *
 * Propriedade verificada pelo ESBMC: o nivel NUNCA passa de LMAX, para qualquer sequencia de respostas do LLM,
 * qualquer vazao de entrada e qualquer ruido do sensor dentro dos limites, em qualquer numero de passos
 * (k-inducao).
 *
 * Fisica (unidades inteiras por passo de controle):
 *   - vazao de entrada qin em [0, QMAX] a cada passo (perturbacao nao controlada)
 *   - valvula aberta escoa QOUT > QMAX
 *   - o comando leva D = 2 passos para chegar a valvula (atuador lento)
 *   - o sensor le o nivel do passo anterior com ruido em [-NOISE, +NOISE]
 *   - o LLM devolve HOLD, OPEN ou uma resposta invalida, escolhida pelo verificador
 * O escudo abre quando a leitura passa do limiar T. Compile com -DT=<limiar> para testar limiares.
 * Sem escudo: -DSEM_ESCUDO. */
#include "escudo.h"

#ifndef T
#define T 900
#endif
#define LMAX 1000
#define QMAX 20
#define QOUT 40
#define NOISE 5

unsigned int nondet_uint(void);
void __ESBMC_assert(_Bool, const char *);

int main(void)
{
  int nivel = (int)(nondet_uint() % (T + 1)); /* estado inicial: qualquer nivel ate o limiar */
  int leitura = nivel;
  int p1 = CMD_HOLD, p2 = CMD_HOLD;            /* comandos em transito ate a valvula */
  int valvula = CMD_HOLD;

  while (1)
  {
    enum cmd llm = (enum cmd)(nondet_uint() % 3u);
#ifdef SEM_ESCUDO
    int cmd = (llm == CMD_OPEN) ? CMD_OPEN : CMD_HOLD;
#else
    int cmd = escudo(leitura, T, llm);
#endif
    valvula = p2; p2 = p1; p1 = cmd;           /* atraso de D = 2 passos */

    int qin = (int)(nondet_uint() % (QMAX + 1u));
    nivel = nivel + qin - (valvula == CMD_OPEN ? QOUT : 0);
    if (nivel < 0) nivel = 0;

    __ESBMC_assert(nivel <= LMAX, "o tanque nunca transborda");

    int ruido = (int)(nondet_uint() % (2u * NOISE + 1u)) - NOISE;
    leitura = nivel + ruido;                   /* lida no proximo passo */
  }
  return 0;
}
