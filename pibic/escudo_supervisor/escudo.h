/* Escudo de segurança (runtime shield) entre o LLM supervisor e a válvula de dreno do tanque T1.
 * Nível e limite em permilagem inteira (0..1000), como o sensor entrega.
 * Comando seguro: OPEN se nível > limite. Abaixo ou no limite, o escudo não interfere. */
#ifndef ESCUDO_H
#define ESCUDO_H

enum cmd { CMD_HOLD = 0, CMD_OPEN = 1, CMD_OTHER = 2 };

static inline enum cmd escudo(int nivel_pm, int limite_pm, enum cmd llm)
{
  if (nivel_pm > limite_pm)
    return CMD_OPEN;                 /* acima do limite: só o comando seguro passa */
  if (llm == CMD_OPEN || llm == CMD_HOLD)
    return llm;                      /* dentro do envelope: repassa o LLM */
  return CMD_HOLD;                   /* saída ilegível do LLM abaixo do limite: estado seguro de repouso */
}

#endif
