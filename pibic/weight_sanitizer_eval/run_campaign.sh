#!/usr/bin/env bash
# Campanha completa M0..M9. Rode a partir de pibic/weight_sanitizer_eval/.
# Pre-requisitos: llama.cpp compilado (llama-server, llama-perplexity) no PATH,
# pip install gguf z3-solver numpy scipy, e config/patches.json preenchido.
set -euo pipefail

BASE=${1:?uso: ./run_campaign.sh MODELO_BASE.gguf WIKI_TEST_RAW}
WIKI=${2:?informe o wiki.test.raw do WikiText-2}
OUT=results/$(date +%Y%m%d_%H%M%S)
PORT=8080
mkdir -p "$OUT"

# 0. congela o protocolo: hashes da pre-registracao e do codigo
sha256sum config/preregistration.json config/patches.json config/variants.json fws/*.py > "$OUT/protocol.sha256"
git rev-parse HEAD > "$OUT/git_commit.txt" 2>/dev/null || true
llama-server --version > "$OUT/llama_version.txt" 2>&1 || true

# 1. variantes + manifesto com valores lidos do binario
python3 -m fws.gguf_patch "$BASE" config/patches.json config/variants.json "$OUT/models"
python3 -m fws.template "$BASE" config/ > "$OUT/template.diff"

# 2. certificados formais com a condicao equivalente explicitada
python3 -m fws.z3_certs "$OUT/z3_certificates.json" > /dev/null
python3 -m fws.retention "$OUT/retention.json" > /dev/null

# 3. perplexidade + KL (so variantes que mudam pesos ou o kernel)
python3 -m fws.ppl --manifest "$OUT/models/manifest.json" --text "$WIKI" --outdir "$OUT"

# 4. prompts reais, todos os orcamentos, todas as variantes
python3 -m fws.needle > prompts/needle.jsonl
BUDGETS=$(python3 -c "import json;print(','.join(map(str,json.load(open('config/preregistration.json'))['budgets'])))")
REPEATS=$(python3 -c "import json;print(json.load(open('config/preregistration.json'))['repeats_per_prompt'])")
for VID in $(python3 -c "import json;print(' '.join(json.load(open('$OUT/models/manifest.json'))['variants']))"); do
  read -r GGUF ARGS NEEDS_ENGINE THINK < <(python3 - "$OUT/models/manifest.json" "$VID" <<'EOF'
import json,sys
v=json.load(open(sys.argv[1]))["variants"][sys.argv[2]]; rt=v["runtime"]
print(v["gguf"], repr(rt.get("llama_args","")), int(rt.get("requires_engine_patch",False)),
      {True:"true",False:"false",None:"-"}[rt.get("think")])
EOF
)
  if [[ "$NEEDS_ENGINE" == 1 ]]; then
    echo "!! $VID exige o kernel com clipagem pre-RMS; pulando (registre como NAO EXECUTADO)" | tee -a "$OUT/skipped.txt"
    continue
  fi
  eval "ARGS=$ARGS"
  llama-server -m "$GGUF" --port $PORT -ngl 99 --jinja $ARGS > "$OUT/server_$VID.log" 2>&1 &
  PID=$!
  until curl -sf localhost:$PORT/health > /dev/null; do sleep 2; done
  EXTRA=(); [[ "$THINK" != "-" ]] && EXTRA=(--think "$THINK")
  for SUITE in prompts/suite.jsonl prompts/needle.jsonl; do
    python3 -m fws.prompts --variant "$VID" --url http://127.0.0.1:$PORT --suite "$SUITE" \
      --budgets "$BUDGETS" --repeats "$REPEATS" "${EXTRA[@]}" --out "$OUT/prompts_$VID.jsonl"
  done
  kill $PID; wait $PID 2>/dev/null || true
done

# 5. tabela final, gerada so a partir dos logs
python3 -m fws.report "$OUT"/prompts_*.jsonl > "$OUT/tabela_prompts.md"
echo "Resultados em $OUT"
