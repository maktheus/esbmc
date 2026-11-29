#!/usr/bin/env bash
# Campanha completa M0..M9 nas duas GPUs. Rode a partir de pibic/weight_sanitizer_eval/.
#
#   source ~/fws/env.sh                      # criado por gpu/setup_gpu.sh
#   ./run_campaign.sh MODELO-F16.gguf
#
# Variaveis opcionais:
#   FWS_GPUS="0 1"     GPUs a usar          FWS_CTX=2048     contexto da PPL
#   FWS_CHUNKS=        limita chunks da PPL FWS_NGL=99       camadas na GPU
#   FWS_SKIP_LMEVAL=1  pula lm-eval         FWS_ALLOW_CPU=1  ensaio sem GPU
#   FWS_LMEVAL_TASKS="gsm8k,ifeval"         (so GERACAO; multipla escolha e nativa)
#   FWS_LMEVAL_LIMIT=                       itens por tarefa (vazio = conjunto completo)
#   FWS_LMEVAL_EXTRA=                       args extras do lm_eval (ex.: --num_fewshot 0)
#   FWS_MC_TASKS="hellaswag,winogrande,mmlu" FWS_MC_N=2000
#   FWS_PREREG=config/preregistration.json  FWS_NEEDLE_LENGTHS="4,16,64,256"
#   FWS_SERVER_CTX=16384  contexto do llama-server (o preflight confere needle e VRAM)
set -euo pipefail

BASE=${1:?uso: ./run_campaign.sh MODELO_BASE.gguf}
WIKI=${FWS_WIKI:?defina FWS_WIKI (source env.sh)}
C4=${FWS_C4:-}
GPUS=(${FWS_GPUS:-0 1})
CTX=${FWS_CTX:-2048}
SERVER_CTX=${FWS_SERVER_CTX:-16384}
NEEDLE_LENGTHS=${FWS_NEEDLE_LENGTHS:-4,16,64,256}
NGL=${FWS_NGL:-99}
TASKS=${FWS_LMEVAL_TASKS:-gsm8k,ifeval}
MC_TASKS=${FWS_MC_TASKS:-hellaswag,winogrande,mmlu}
MC_N=${FWS_MC_N:-2000}
DATA=${FWS_DATA:-$(dirname "$WIKI")/..}
PREREG=${FWS_PREREG:-config/preregistration.json}
OUT=${FWS_OUT:-results/$(date +%Y%m%d_%H%M%S)}
CHUNK_ARGS=(); [[ -n "${FWS_CHUNKS:-}" ]] && CHUNK_ARGS=(--chunks "$FWS_CHUNKS")
# Varios logs sao abertos em modo append (prompts_*.jsonl, skipped.txt, *.out):
# reutilizar uma pasta misturaria duas rodadas na mesma evidencia.
if [[ -d "$OUT" && -n "$(ls -A "$OUT" 2>/dev/null)" ]]; then
  echo "ERRO: $OUT ja tem arquivos de outra rodada. Use outra FWS_OUT ou apague a pasta." >&2
  exit 2
fi
mkdir -p "$OUT"
say() { printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$OUT/campaign.log"; }

pre_json() { python3 -c "import json;print(json.load(open('$PREREG'))$1)"; }
BUDGETS=$(pre_json "['budgets']" | tr -d '[] ')
REPEATS=$(pre_json "['repeats_per_prompt']")

# --- 0. preflight + congelamento do protocolo ------------------------------------
say "preflight"
PF=(); [[ -n "${FWS_ALLOW_CPU:-}" ]] && PF=(--allow-cpu)
python3 -m fws.preflight "$BASE" --ctx "$CTX" --gpus "${#GPUS[@]}" --text "$WIKI" \
  --server-ctx "$SERVER_CTX" --needle-lengths "$NEEDLE_LENGTHS" \
  "${CHUNK_ARGS[@]}" --outdir "$OUT" "${PF[@]}"
MODE=$(python3 -c "import json;print(json.load(open('$OUT/plan.json'))['plan']['mode'])")
SPLIT_ARGS=$(python3 -c "import json;print(' '.join(json.load(open('$OUT/plan.json'))['plan']['llama_gpu_args']))")
sha256sum config/*.json prompts/*.jsonl fws/*.py > "$OUT/protocol.sha256"
git rev-parse HEAD > "$OUT/git_commit.txt" 2>/dev/null || true
git status --porcelain > "$OUT/git_dirty.txt" 2>/dev/null || true
nvidia-smi -q > "$OUT/nvidia_smi.txt" 2>/dev/null || true

# Em modo split todas as GPUs servem UM processo; o "worker" unico enxerga todas.
if [[ "$MODE" == "split" ]]; then
  WORKERS=("$(IFS=,; echo "${GPUS[*]}")")
else
  WORKERS=("${GPUS[@]}")
fi
say "modo=$MODE workers=${WORKERS[*]}"

# --- 1. variantes, template, certificados -----------------------------------------
say "variantes"
python3 -m fws.gguf_patch "$BASE" config/patches.json config/variants.json "$OUT/models" | tee "$OUT/variants.txt"
python3 -m fws.template "$BASE" config/ > "$OUT/template.diff" 2>&1 || say "template: PATCH-04 nao aplicavel (ver template.diff)"
python3 -m fws.z3_certs "$OUT/z3_certificates.json" > /dev/null
python3 -m fws.retention "$OUT/retention.json" > /dev/null
MAN="$OUT/models/manifest.json"
ALL_V=($(python3 -c "import json;print(' '.join(json.load(open('$MAN'))['variants']))"))
REST=(); for v in "${ALL_V[@]}"; do [[ "$v" != M0 ]] && REST+=("$v"); done

# reparte a lista em N pedacos round-robin: chunk_of INDICE_WORKER
chunk_of() { local i=$1 n=${#WORKERS[@]} out=(); for k in "${!REST[@]}"; do (( k % n == i )) && out+=("${REST[$k]}"); done; (IFS=,; echo "${out[*]}"); }

# --- 2. determinismo entre GPUs ---------------------------------------------------
# Mesma variante, GPUs diferentes, tem de dar a MESMA PPL. Se nao der, comparar
# M1 na GPU0 com M4 na GPU1 mistura efeito do patch com efeito do hardware.
if [[ "$MODE" == "parallel" && ${#WORKERS[@]} -gt 1 ]]; then
  say "determinismo: M0 em cada GPU (4 chunks)"
  for g in "${WORKERS[@]}"; do
    CUDA_VISIBLE_DEVICES=$g llama-perplexity -m "$BASE" -f "$WIKI" -c "$CTX" -ngl "$NGL" --chunks 4 \
      -b 512 -ub 512 > "$OUT/determinism_gpu$g.log" 2>&1 &
  done; wait
  python3 - "$OUT" "${WORKERS[@]}" <<'EOF' | tee -a "$OUT/campaign.log"
import sys, re, pathlib
out, gpus = pathlib.Path(sys.argv[1]), sys.argv[2:]
vals = {g: re.search(r"Final estimate:\s*PPL\s*=\s*([\d.]+)", (out / f"determinism_gpu{g}.log").read_text()) for g in gpus}
ppl = {g: (m.group(1) if m else None) for g, m in vals.items()}
same = len(set(ppl.values())) == 1 and None not in ppl.values()
(out / "determinism.txt").write_text(f"{ppl} identicas={same}\n")
print("determinismo:", ppl, "OK" if same else "!! DIFERENTES: rode todas as variantes numa GPU so (FWS_GPUS=0)")
EOF
fi

# --- 3. perplexidade + KL ----------------------------------------------------------
for DS in wikitext2 c4; do
  TEXT=$WIKI; [[ $DS == c4 ]] && TEXT=$C4
  [[ -z "$TEXT" || ! -f "$TEXT" ]] && { say "PPL $DS: texto ausente, pulando"; continue; }
  say "PPL $DS: base M0"
  CUDA_VISIBLE_DEVICES=${WORKERS[0]} python3 -m fws.ppl --manifest "$MAN" --text "$TEXT" --dataset $DS \
    --ctx "$CTX" "${CHUNK_ARGS[@]}" --extra "-ngl $NGL -b 512 -ub 512 $SPLIT_ARGS" --variants M0 --make-base --outdir "$OUT"
  say "PPL $DS: variantes em ${#WORKERS[@]} worker(s)"
  for i in "${!WORKERS[@]}"; do
    LIST=$(chunk_of "$i"); [[ -z "$LIST" ]] && continue
    CUDA_VISIBLE_DEVICES=${WORKERS[$i]} python3 -m fws.ppl --manifest "$MAN" --text "$TEXT" --dataset $DS \
      --ctx "$CTX" "${CHUNK_ARGS[@]}" --extra "-ngl $NGL -b 512 -ub 512 $SPLIT_ARGS" --variants "$LIST" \
      --tag "w$i" --outdir "$OUT" > "$OUT/ppl_${DS}_w$i.out" 2>&1 &
  done; wait
  rm -f "$OUT/$DS.M0.kld"        # dezenas de GB; o resumo ja esta nos .json
done

# --- 3b. multipla escolha nativa (mesmo kernel da PPL, itens com semente fixa) -----
say "multipla escolha: $MC_TASKS (n=$MC_N)"
CUDA_VISIBLE_DEVICES=${WORKERS[0]} python3 -m fws.mc_eval --manifest "$MAN" --variants M0 --data-dir "$DATA" \
  --tasks "$MC_TASKS" --n "$MC_N" --extra "-ngl $NGL $SPLIT_ARGS" --outdir "$OUT" > "$OUT/mc_M0.out" 2>&1
for i in "${!WORKERS[@]}"; do
  LIST=$(chunk_of "$i"); [[ -z "$LIST" ]] && continue
  CUDA_VISIBLE_DEVICES=${WORKERS[$i]} python3 -m fws.mc_eval --manifest "$MAN" --variants "$LIST" --data-dir "$DATA" \
    --tasks "$MC_TASKS" --n "$MC_N" --extra "-ngl $NGL $SPLIT_ARGS" --outdir "$OUT" > "$OUT/mc_w$i.out" 2>&1 &
done; wait

# --- 4. prompts (+ lm-eval) por variante, um servidor por GPU ----------------------
python3 -m fws.needle "$NEEDLE_LENGTHS" > "$OUT/needle.jsonl"

serve_and_eval() {   # $1=worker_idx  $2=lista de variantes
  # Separado de proposito: em `local i=$1 port=$((8080 + i))` o bash expande a
  # aritmetica ANTES de criar o i local e usa o i global (resto de um laco
  # anterior). No ensaio isso pos o M0 na porta 8081.
  local i=$1
  local port=$((8080 + i)) dev=${WORKERS[$i]}
  IFS=, read -ra VS <<< "$2"
  for VID in "${VS[@]}"; do
    read -r GGUF NEEDS TKW ARGS < <(python3 - "$MAN" "$VID" <<'EOF'
import json, sys
v = json.load(open(sys.argv[1]))["variants"][sys.argv[2]]; rt = v["runtime"]
tkw = rt.get("template_kwargs")
print(v["gguf"], int(rt.get("requires_engine_patch", False)),
      json.dumps(tkw, separators=(",", ":")) if tkw else "-", rt.get("llama_args", ""))
EOF
)
    if [[ "$NEEDS" == 1 ]]; then
      echo "$VID: exige kernel com clipagem pre-RMS -- NAO EXECUTADO" >> "$OUT/skipped.txt"; continue
    fi
    if [[ "$ARGS" == *chat-template-file* && ! -f config/template_patched.jinja ]]; then
      echo "$VID: template sem default('xhigh') -- NAO EXECUTADO" >> "$OUT/skipped.txt"; continue
    fi
    CUDA_VISIBLE_DEVICES=$dev llama-server -m "$GGUF" --port $port -ngl "$NGL" -c "$SERVER_CTX" -np 1 --jinja \
      --seed 1234 $SPLIT_ARGS $ARGS > "$OUT/server_$VID.log" 2>&1 &
    local pid=$!
    for _ in $(seq 300); do curl -sf localhost:$port/health >/dev/null && break; sleep 2; done
    curl -sf localhost:$port/health >/dev/null || { echo "$VID: servidor nao subiu" >> "$OUT/skipped.txt"; kill $pid; continue; }
    local extra=(); [[ "$TKW" != "-" ]] && extra=(--template-kwargs "$TKW")
    for SUITE in prompts/suite.jsonl "$OUT/needle.jsonl"; do
      python3 -m fws.prompts --variant "$VID" --url "http://127.0.0.1:$port" --suite "$SUITE" \
        --budgets "$BUDGETS" --repeats "$REPEATS" "${extra[@]}" --out "$OUT/prompts_$VID.jsonl" \
        >> "$OUT/prompts_$VID.out" 2>&1
    done
    if [[ -z "${FWS_SKIP_LMEVAL:-}" ]] && command -v lm_eval >/dev/null; then
      # So tarefas de GERACAO: local-chat-completions nao precisa de tokenizer.
      # (loglikelihood via local-completions contra llama-server erraria o ctxlen;
      #  ver fws/mc_eval.py). O template da variante e aplicado pelo servidor.
      local lim=(); [[ -n "${FWS_LMEVAL_LIMIT:-}" ]] && lim=(--limit "$FWS_LMEVAL_LIMIT")
      lm_eval --model local-chat-completions --tasks "$TASKS" --apply_chat_template --log_samples "${lim[@]}" \
        ${FWS_LMEVAL_EXTRA:-} \
        --model_args "model=$VID,base_url=http://127.0.0.1:$port/v1/chat/completions,num_concurrent=1,max_retries=3" \
        --output_path "$OUT/lm_eval_$VID" >> "$OUT/lm_eval_$VID.out" 2>&1 \
        || echo "$VID: lm_eval falhou (ver lm_eval_$VID.out)" >> "$OUT/skipped.txt"
    fi
    kill $pid; wait $pid 2>/dev/null || true
  done
}

say "prompts: M0 + variantes"
# M0 entra em todo worker? Nao: M0 roda uma vez, no worker 0, antes dos demais.
serve_and_eval 0 M0
for i in "${!WORKERS[@]}"; do
  LIST=$(chunk_of "$i"); [[ -n "$LIST" ]] && serve_and_eval "$i" "$LIST" &
done; wait

# --- 5. tabelas so a partir dos logs ----------------------------------------------
python3 -m fws.report "$OUT"/prompts_*.jsonl > "$OUT/tabela_prompts.md"
python3 -m fws.summary "$OUT" > "$OUT/RESUMO.md"
say "fim. Resumo: $OUT/RESUMO.md"
