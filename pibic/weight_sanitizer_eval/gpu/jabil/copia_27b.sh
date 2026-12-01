#!/usr/bin/env bash
# Copia M0, M1 e M8 do Qwen 3.8 27B da Jabil para o WSL, conferindo o tamanho e repetindo se a conexao cair.
# Rodar no Git Bash do Windows (usa a chave SSH do Windows). Destino: \\wsl.localhost\Ubuntu\root\fws\m27
H=msuchoa_local@10.56.36.64
D=//wsl.localhost/Ubuntu/root/fws/m27
S=16810714464
P=sha256-f5f1dd8920d417aac2718b0bda3403da274301efdd6760b4f0f4b864ff2ad57d
declare -A SRC=([M0]="fws/variants/M0.gguf" [M1]="fws/variants/$P.M1.gguf" [M8]="fws/variants/$P.M8.gguf")
for v in M0 M1 M8; do
  for tent in 1 2 3 4 5 6; do
    tam=$(stat -c %s "$D/$v.gguf" 2>/dev/null || echo 0)
    [ "$tam" = "$S" ] && { echo "$v ok"; break; }
    echo "$v tentativa $tent ($(date +%H:%M), tinha $tam bytes)"
    scp -q -o ServerAliveInterval=15 -o ServerAliveCountMax=8 "$H:${SRC[$v]}" "$D/$v.gguf" 2>&1 | grep -vi "quantum\|vulnerable\|upgraded"
  done
done
ls -la "$D"
