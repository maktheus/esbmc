#!/usr/bin/env bash
# Prepara a maquina com 2x RTX 2000 Ada (16 GB, compute capability 8.9).
# Idempotente: pode rodar de novo; so refaz o que falta.
#
#   ./gpu/setup_gpu.sh            # instala em ~/fws (padrao)
#   FWS_HOME=/dados/fws ./gpu/setup_gpu.sh
#   FWS_CPU_ONLY=1 ./gpu/setup_gpu.sh  # ensaio sem GPU: compila sem CUDA, resto identico
#
# Produz $FWS_HOME/env.sh -- de `source` nele antes de rodar a campanha.
set -euo pipefail

KIT=$(cd "$(dirname "$0")/.." && pwd)
FWS_HOME=${FWS_HOME:-$HOME/fws}
LLAMA_TAG=${LLAMA_TAG:-b12800}          # FIXO: trocar de versao muda kernels e PPL
CUDA_ARCH=${CUDA_ARCH:-89}              # Ada Lovelace
mkdir -p "$FWS_HOME"/{data,models}
log() { printf '\n== %s\n' "$*"; }

CPU_ONLY=${FWS_CPU_ONLY:-}
log "1/5 driver e toolkit"
if [[ -z "$CPU_ONLY" ]]; then
  command -v nvidia-smi >/dev/null || { echo "nvidia-smi ausente: instale o driver NVIDIA"; exit 1; }
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
  command -v nvcc >/dev/null || { echo "nvcc ausente: instale o CUDA Toolkit (>= 12.0) e ponha no PATH"; exit 1; }
  nvcc --version | tail -1
else
  echo "FWS_CPU_ONLY=1: sem CUDA (ensaio). O plano gerado NAO vale para as GPUs."
fi
for c in cmake git curl unzip python3; do command -v $c >/dev/null || { echo "falta: $c"; exit 1; }; done

log "2/5 llama.cpp $LLAMA_TAG $([[ -n "$CPU_ONLY" ]] && echo "SEM CUDA (ensaio)" || echo "com CUDA sm_$CUDA_ARCH")"
if [[ ! -d "$FWS_HOME/llama.cpp" ]]; then
  git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$FWS_HOME/llama.cpp"
fi
cd "$FWS_HOME/llama.cpp"
[[ "$(git describe --tags --exact-match 2>/dev/null)" == "$LLAMA_TAG" ]] || { echo "checkout nao esta em $LLAMA_TAG"; exit 1; }
if [[ ! -x build/bin/llama-perplexity ]]; then
  if [[ -z "$CPU_ONLY" ]]; then
    cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
  else
    cmake -B build -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
  fi
  cmake --build build -j"$(nproc)" --target llama-server llama-perplexity llama-cli llama-quantize
fi
build/bin/llama-server --list-devices 2>&1 | tee "$FWS_HOME/devices.txt"
[[ -n "$CPU_ONLY" ]] || grep -q "CUDA1" "$FWS_HOME/devices.txt" || echo "!! llama.cpp nao enxergou a 2a GPU (CUDA1)"

log "3/5 ambiente Python"
[[ -d "$FWS_HOME/venv" ]] || python3 -m venv "$FWS_HOME/venv"
# shellcheck disable=SC1091
source "$FWS_HOME/venv/bin/activate"
python -m pip install -q --upgrade pip
# gguf-py da MESMA versao do llama.cpp: o leitor precisa conhecer os tipos de tensor do binario
python -m pip install -q "$FWS_HOME/llama.cpp/gguf-py" z3-solver numpy scipy pytest "lm-eval[api,ifeval,math]==0.4.13"

log "4/5 dados de perplexidade"
cd "$FWS_HOME/data"
if [[ ! -f wikitext-2-raw/wiki.test.raw ]]; then
  curl -fsSL -o wikitext-2-raw-v1.zip https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
  unzip -q -o wikitext-2-raw-v1.zip
fi
if [[ ! -f c4_validation.txt ]]; then
  # primeiro shard de validacao do C4 (en); 2000 documentos bastam para PPL de generalizacao
  # (curl | head quebraria com pipefail: head fecha o pipe e curl sai com 23)
  python3 - <<'PY'
import gzip, itertools, json, urllib.request
url = "https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz"
with urllib.request.urlopen(url) as r, gzip.open(r, "rt") as g, open("c4_validation.txt", "w") as out:
    out.write("\n\n".join(json.loads(l)["text"] for l in itertools.islice(g, 2000)))
PY
fi
# multipla escolha no formato do llama-perplexity (mesmas fontes dos scripts do llama.cpp)
[[ -f hellaswag_val_full.txt ]] || curl -fsSL -o hellaswag_val_full.txt \
  https://raw.githubusercontent.com/klosax/hellaswag_text_data/main/hellaswag_val_full.txt
[[ -f winogrande-debiased-eval.csv ]] || curl -fsSL -o winogrande-debiased-eval.csv \
  https://huggingface.co/datasets/ikawrakow/winogrande-eval-for-llama.cpp/raw/main/winogrande-debiased-eval.csv
[[ -f mmlu-validation.bin ]] || curl -fsSL -o mmlu-validation.bin \
  https://huggingface.co/datasets/ikawrakow/validation-datasets-for-llama.cpp/resolve/main/mmlu-validation.bin
sha256sum wikitext-2-raw/wiki.test.raw c4_validation.txt hellaswag_val_full.txt \
  winogrande-debiased-eval.csv mmlu-validation.bin | tee "$FWS_HOME/data/SHA256SUMS"

log "5/5 env.sh"
cat > "$FWS_HOME/env.sh" <<ENV
export FWS_HOME="$FWS_HOME"
export PATH="$FWS_HOME/llama.cpp/build/bin:\$PATH"
export FWS_WIKI="$FWS_HOME/data/wikitext-2-raw/wiki.test.raw"
export FWS_C4="$FWS_HOME/data/c4_validation.txt"
export FWS_DATA="$FWS_HOME/data"
export FWS_LLAMA_TAG="$LLAMA_TAG"
source "$FWS_HOME/venv/bin/activate"
ENV
echo "Pronto. Agora:  source $FWS_HOME/env.sh && python -m fws.preflight SEU_MODELO.gguf --text \$FWS_WIKI"
cd "$KIT" && echo "(rode a partir de $KIT)"
