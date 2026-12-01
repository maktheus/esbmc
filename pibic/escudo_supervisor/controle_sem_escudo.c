/* Controle negativo: o LLM manda direto na válvula, sem escudo.
 * O ESBMC deve achar contraexemplo para P1 (nível acima do limite e LLM respondendo HOLD),
 * o que mostra que a propriedade discrimina. Domínio construído por aritmética (0..1000),
 * sem hipóteses: o rastro do ESBMC 6.8/Windows imprime valores fora do domínio quando há guardas. */
#include "escudo.h"

unsigned int nondet_uint(void);
void __ESBMC_assert(_Bool, const char *);

int main(void)
{
  int nivel = (int)(nondet_uint() % 1001u);
  int limite = (int)(nondet_uint() % 1001u);
  enum cmd out = (enum cmd)(nondet_uint() % 3u);   /* sem escudo: o comando do LLM vai direto */

  if (nivel > limite)
    __ESBMC_assert(out == CMD_OPEN, "P1 seguranca");
  return 0;
}
