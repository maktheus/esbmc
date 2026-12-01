#!/usr/bin/env bash
# Teste do patch de clipagem pre-RMS (llama_b12800_qwen35_clip.patch) no Bespoke-Nimble-9B, que usa a
# mesma arquitetura qwen35 do Qwen 3.8 27B. Tres medicoes de KL contra a referencia sem clipagem:
#   desligado: binario com o patch, sem as variaveis  -> deve dar KL = 0 (o patch nao muda nada desligado)
#   clip16   : tau = 16 em camadas de atencao completa -> mostra se a clipagem do sanitizador age
#   clip1    : tau = 1 nas mesmas camadas                -> controle positivo (a clipagem tem que mudar a saida)
# Uso (no WSL): bash teste_clip_nimble.sh <modelo.gguf> <texto.txt> <saida>
set -u
B=/root/fws/llama.cpp/build/bin/llama-perplexity
M="$1"; T="$2"; O="$3"; mkdir -p "$O"
P="-ngl 99 -c 512 -b 512 --chunks 20 --seed 0"
SITES="3:post,3:q,3:k,7:post,7:q,7:k,15:post,31:q"
$B -m "$M" -f "$T" --kl-divergence-base "$O/base.kld" $P > "$O/base.log" 2>&1
$B -m "$M" --kl-divergence --kl-divergence-base "$O/base.kld" $P > "$O/desligado.log" 2>&1
FWS_CLIP_TAU=16 FWS_CLIP_SITES=$SITES $B -m "$M" --kl-divergence --kl-divergence-base "$O/base.kld" $P > "$O/clip16.log" 2>&1
FWS_CLIP_TAU=1  FWS_CLIP_SITES=$SITES $B -m "$M" --kl-divergence --kl-divergence-base "$O/base.kld" $P > "$O/clip1.log" 2>&1
for f in base desligado clip16 clip1; do
  echo "== $f"; grep -E "Final estimate|Mean PPL\(Q\)|Mean +KLD|Same top|error|failed" "$O/$f.log" | head -5
done
