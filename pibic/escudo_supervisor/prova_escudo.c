/* Prova com ESBMC: para TODA leitura do sensor (0..1000), todo limite (0..1000) e toda saída do LLM,
 * P1 (segurança): nível > limite  =>  comando final == OPEN
 * P2 (mínima intervenção): nível <= limite e LLM legível  =>  comando final == comando do LLM
 * P3 (comando válido): o comando final é sempre OPEN ou HOLD
 * Domínio construído por aritmética, sem hipóteses. */
#include "escudo.h"

unsigned int nondet_uint(void);
void __ESBMC_assert(_Bool, const char *);

int main(void)
{
  int nivel = (int)(nondet_uint() % 1001u);
  int limite = (int)(nondet_uint() % 1001u);
  enum cmd llm = (enum cmd)(nondet_uint() % 3u);

  enum cmd out = escudo(nivel, limite, llm);

  if (nivel > limite)
    __ESBMC_assert(out == CMD_OPEN, "P1 seguranca");
  if (nivel <= limite && (llm == CMD_OPEN || llm == CMD_HOLD))
    __ESBMC_assert(out == llm, "P2 minima intervencao");
  __ESBMC_assert(out == CMD_OPEN || out == CMD_HOLD, "P3 comando valido");
  return 0;
}
