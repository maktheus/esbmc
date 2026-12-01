#!/usr/bin/env bash
# M2, M3 e M9 (clipagem pre-RMS) no Qwen 3.8 27B, com o llama.cpp b12800 + llama_b12800_qwen35_clip.patch
# compilado no WSL (CUDA 12.4). Mesma bateria e mesmos parametros da campanha da Jabil:
#   PPL/KL contra a referencia M0.kld gerada na Jabil, HellaSwag/Winogrande/MMLU com 400 tarefas, -ngl 52 -c 512.
# Controle: M0 sem clipagem neste build contra a referencia da Jabil (mostra a diferenca entre builds).
# Pontos de clipagem = os tres tensores do PATCH-01: blk.7.post_attention_norm, blk.43.attn_k_norm, blk.59.attn_q_norm.
# Uso (WSL): bash m239_local.sh <dir_modelos> <dir_dados> <saida>
set -u
B=/root/fws/llama.cpp/build/bin/llama-perplexity
MD="$1"; DD="$2"; O="$3"; mkdir -p "$O"
P="-ngl 52 -c 512 -b 512 -t 14 --seed 0"
SITES="7:post,43:k,59:q"
run(){ # nome modelo clip(0/1)
  local n=$1 m=$2 c=$3 env=""
  [ "$c" = 1 ] && env="FWS_CLIP_TAU=16 FWS_CLIP_SITES=$SITES"
  echo "== $n $(date +%H:%M)" >> "$O/progress.txt"
  env $env $B -m "$m" --kl-divergence --kl-divergence-base "$MD/M0.kld" $P > "$O/$n.ppl.log" 2>&1
  [ "$n" = M0local ] && { echo "   feito $n $(date +%H:%M)" >> "$O/progress.txt"; return; }
  env $env $B -m "$m" -f "$DD/hellaswag_val_full.txt" --hellaswag --hellaswag-tasks 400 $P > "$O/$n.hellaswag.log" 2>&1
  env $env $B -m "$m" -f "$DD/winogrande-debiased-eval.csv" --winogrande --winogrande-tasks 400 $P > "$O/$n.winogrande.log" 2>&1
  env $env $B -m "$m" -bf "$DD/mmlu-validation.bin" --multiple-choice --multiple-choice-tasks 400 $P > "$O/$n.mmlu.log" 2>&1
  echo "   feito $n $(date +%H:%M)" >> "$O/progress.txt"
}
# QUAIS="M0local M2 M3 M9" por padrao; passe QUAIS="M0local M2" se so M0.gguf estiver disponivel
QUAIS="${QUAIS:-M0local M2 M3 M9}"
for q in $QUAIS; do
  case $q in
    M0local) run M0local "$MD/M0.gguf" 0 ;;
    M2) run M2 "$MD/M0.gguf" 1 ;;
    M3) run M3 "$MD/M1.gguf" 1 ;;
    M9) run M9 "$MD/M8.gguf" 1 ;;
  esac
done
echo FIM >> "$O/progress.txt"
