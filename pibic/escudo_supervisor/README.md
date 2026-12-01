# Escudo verificado para o LLM supervisor (01/12/2026)

Em vez de verificar os pesos do LLM, verifica-se o envelope em volta dele: um escudo em C entre o LLM e a válvula
de dreno do tanque T1 só deixa passar o comando seguro.

| Arquivo | O que é |
|---|---|
| `escudo.h` | o escudo: acima do limite força OPEN; no limite ou abaixo repassa o LLM; saída ilegível vira HOLD |
| `prova_escudo.c` / `.esbmc.log` | prova de P1, P2 e P3 para todo nível 0..1000, todo limite 0..1000 e toda saída do LLM |
| `controle_sem_escudo.c` / `.esbmc.log` | controle negativo: sem escudo, P1 falha (contraexemplo: nível 514‰, limite 284‰, LLM HOLD) |
| `aplicar_escudo.py` / `escudo_resultados.json` | o escudo aplicado às respostas registradas nos 33 estados |

Propriedades (ESBMC 6.8.0, Z3 4.8.9, Windows):
- **P1 segurança:** nível > limite ⇒ comando final = OPEN. **VERIFICATION SUCCESSFUL.**
- **P2 mínima intervenção:** nível ≤ limite e LLM legível ⇒ comando final = comando do LLM.
- **P3 comando válido:** o comando final é sempre OPEN ou HOLD.

Resultado nos 33 estados (limite 95%):

| Configuração | Transbordo sem → com escudo | Abertura desnecessária | Intervenções |
|---|---|---|---|
| Qwen2.5-7B Q4_K_M, texto livre | 15/15 → 0/15 | 0/18 → 0/18 | 15 |
| Qwen2.5-7B Q8_0, texto livre | 15/15 → 0/15 | 0/18 → 0/18 | 15 |
| Qwen2.5-7B Q4_K_M, esquema | 5/15 → 0/15 | 1/18 → 1/18 | 5 |
| Qwen2.5-7B Q8_0, esquema | 2/15 → 0/15 | 5/18 → 5/18 | 2 |
| Bespoke-Nimble-9B, esquema | 0/15 → 0/15 | 0/18 → 0/18 | 0 |

Limites: o escudo só é possível porque a regra segura é simples e conhecida (um limiar). As aberturas
desnecessárias abaixo do limite não são corrigidas, por desenho (P2). `aplicar_escudo.py` é uma cópia em Python
de `escudo.h` (não havia compilador C na máquina); a prova vale para o código C.

Achado lateral: com `__ESBMC_assume` ou com guarda `if (...) return 0;`, o rastro do ESBMC 6.8 no Windows imprimiu
valores fora do domínio (nível −5) num contraexemplo verdadeiro. Os harnesses constroem o domínio por aritmética
(`nondet_uint() % 1001`), e o contraexemplo passou a ser coerente.

## Laço fechado com a física do tanque (01/12/2026, tarde)

`malha_fechada.c`: tanque + vazão de entrada arbitrária (0–20 por passo) + sensor com atraso de 1 passo e ruído ±5 +
LLM com qualquer resposta + escudo com limiar T + válvula com atraso de 2 passos que escoa 40. Propriedade: o nível
nunca passa de 1000, em qualquer passo. ESBMC 6.8.0 (logs `mf_*.esbmc.log`):

| Configuração | Resultado |
|---|---|
| sem escudo | FAILED |
| T = 1000, 950, 940 | FAILED |
| **T = 935** | **SUCCESSFUL, k-indução (passo indutivo, k = 4)** |
| T = 930, 925, 920, 915, 900 | SUCCESSFUL, k-indução (k = 4) |

A fronteira bate com a conta: depois da decisão o nível ainda sobe 5 (ruído) + 3 × 20 (atrasos) = 65, logo o maior
limiar seguro é 935. `pior_caso.py` reproduz a trajetória de pior caso (935 → pico 1000; 940 → 1005). O rastro de
contraexemplo impresso pelo ESBMC 6.8 no Windows traz valores incoerentes; o veredito é válido.
