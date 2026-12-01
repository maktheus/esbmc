#!/usr/bin/env bash
# Espera as tres variantes do 27B chegarem inteiras ao WSL e roda m239_local.sh (M0 controle, M2, M3, M9).
D=/root/fws/m27; S=16810714464
until [ "$(stat -c %s $D/M0.gguf 2>/dev/null)" = "$S" ] && [ "$(stat -c %s $D/M1.gguf 2>/dev/null)" = "$S" ] && [ "$(stat -c %s $D/M8.gguf 2>/dev/null)" = "$S" ]; do sleep 60; done
sleep 30
bash /mnt/c/uchoa/esbmc/pibic/weight_sanitizer_eval/gpu/jabil/m239_local.sh $D /root/fws/data27 /root/fws/runs_m239
