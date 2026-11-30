#!/usr/bin/env bash
# Verificacao de ~10 min nas 2 GPUs REAIS, antes da campanha com o modelo real.
#
#   source ~/fws/env.sh && ./gpu/smoke_gpu.sh
#
# Usa um Llama de 15M com os valores do relatorio plantados (gpu/make_fake_model.py)
# e roda a MESMA campanha do ensaio em CPU, agora em CUDA. Checa o que o ensaio em
# CPU nao podia: build CUDA, as duas placas, offload, split por camada,
# determinismo entre GPUs e servidor por GPU. Sai 0 so se tudo passar.
set -uo pipefail

KIT=$(cd "$(dirname "$0")/.." && pwd)
: "${FWS_HOME:?rode 'source ~/fws/env.sh' antes}"
S="$FWS_HOME/smoke"
# FWS_SMOKE_CPU=1: autoteste do proprio script sem GPU (etapas 1/3/4 DEVEM falhar)
CPU_ENV=(); [[ -n "${FWS_SMOKE_CPU:-}" ]] && CPU_ENV=(FWS_ALLOW_CPU=1 FWS_NGL=0)
mkdir -p "$S"
PASS=0; FAIL=0
ok()   { echo "  PASS  $*"; PASS=$((PASS + 1)); }
bad()  { echo "  FAIL  $*"; FAIL=$((FAIL + 1)); }
step() { printf '\n== %s\n' "$*"; }

step "1. dispositivos"
N=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')
[[ "$N" -ge 2 ]] && ok "nvidia-smi ve $N GPUs" || bad "nvidia-smi ve $N GPU(s), esperado 2"
llama-server --list-devices > "$S/devices.txt" 2>&1
for d in CUDA0 CUDA1; do grep -q "$d" "$S/devices.txt" && ok "llama.cpp ve $d" || bad "llama.cpp nao ve $d (build sem CUDA?)"; done

step "2. modelo de ensaio"
python3 "$KIT/gpu/make_fake_model.py" "$S" > /dev/null && ok "fake_orig.gguf gerado" || { bad "gerar modelo"; exit 1; }
M="$S/fake_orig.gguf"; WIKI=${FWS_WIKI:?}

step "3. offload em cada GPU e determinismo"
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g llama-perplexity -m "$M" -f "$WIKI" -c 128 --chunks 8 -ngl 99 -b 512 -ub 512 \
    > "$S/ppl_gpu$g.log" 2>&1
  if grep -qE "offloaded [0-9]+/[0-9]+ layers to GPU" "$S/ppl_gpu$g.log"; then
    ok "GPU $g: $(grep -oE 'offloaded [0-9]+/[0-9]+ layers to GPU' "$S/ppl_gpu$g.log" | head -1)"
  else bad "GPU $g: nenhuma camada na GPU (ver $S/ppl_gpu$g.log)"; fi
done
P0=$(grep -oP 'Final estimate: PPL = \K[\d.]+' "$S/ppl_gpu0.log"); P1=$(grep -oP 'Final estimate: PPL = \K[\d.]+' "$S/ppl_gpu1.log")
[[ -n "$P0" && "$P0" == "$P1" ]] && ok "PPL identica nas duas GPUs ($P0)" \
  || bad "PPL difere entre GPUs: '$P0' vs '$P1' -> rode a campanha com FWS_GPUS=0"

step "4. split por camada nas duas placas"
CUDA_VISIBLE_DEVICES=0,1 llama-perplexity -m "$M" -f "$WIKI" -c 128 --chunks 8 -ngl 99 -b 512 -ub 512 \
  --split-mode layer --tensor-split 1,1 > "$S/ppl_split.log" 2>&1
PS=$(grep -oP 'Final estimate: PPL = \K[\d.]+' "$S/ppl_split.log")
[[ -n "$PS" ]] && ok "split layer roda (PPL $PS)" || bad "split layer falhou (ver $S/ppl_split.log)"
grep -q "CUDA1" "$S/ppl_split.log" && ok "split usa CUDA1" || bad "split nao aloca nada em CUDA1"

step "5. campanha completa em CUDA (config de ensaio)"
rm -rf -- "${S:?}/kit" "${S:?}/run" && cp -r "$KIT" "$S/kit" && cp "$S/patches.json" "$S/kit/config/patches.json"
python3 - "$S/kit/config" <<'EOF'
import json, sys
p = json.load(open(f"{sys.argv[1]}/preregistration.json"))
p.update(budgets=[16, 64], repeats_per_prompt=1)
json.dump(p, open(f"{sys.argv[1]}/prereg_smoke.json", "w"))
EOF
( cd "$S/kit" && env "${CPU_ENV[@]}" FWS_CTX=128 FWS_CHUNKS=8 FWS_MC_N=40 FWS_NEEDLE_LENGTHS=1 FWS_SERVER_CTX=128 \
    FWS_LMEVAL_LIMIT=2 FWS_LMEVAL_EXTRA="--num_fewshot 0" FWS_PREREG=config/prereg_smoke.json FWS_OUT="$S/run" \
    ./run_campaign.sh "$M" > "$S/campaign.out" 2>&1 )
RC=$?
[[ $RC -eq 0 ]] && ok "run_campaign.sh saiu 0" || bad "run_campaign.sh saiu $RC (ver $S/campaign.out)"
R="$S/run"
grep -q "modo: parallel" "$S/campaign.out" && ok "preflight escolheu parallel" || bad "preflight nao escolheu parallel"
grep -q "identicas=True" "$R/determinism.txt" 2>/dev/null && ok "determinismo da campanha" || bad "determinismo da campanha"
python3 - "$R" <<'EOF' && ok "PPL/KL, multipla escolha e prompts sem falha" || bad "artefatos com falha (ver acima)"
import json, sys, glob, pathlib
R = pathlib.Path(sys.argv[1]); errs = []
for f in glob.glob(f"{R}/ppl_*.json"):
    for v, r in json.load(open(f)).items():
        if r.get("returncode", 0) != 0 or ("ppl" not in r and "same_binary_as" not in r and "skipped" not in r):
            errs.append(f"{f}:{v}")
for v in ("M0", "M1", "M4", "M5", "M8"):
    if not (R / f"mc_{v}.json").exists(): errs.append(f"mc_{v}.json ausente")
for f in glob.glob(f"{R}/prompts_*.jsonl"):
    e = sum(1 for l in open(f) if json.loads(l)["error"])
    if e: errs.append(f"{f}: {e} erros")
if not glob.glob(f"{R}/lm_eval_M0/**/results_*.json", recursive=True): errs.append("lm_eval M0 sem resultados")
if not (R / "RESUMO.md").exists(): errs.append("RESUMO.md ausente")
print("\n".join("    " + e for e in errs)); sys.exit(1 if errs else 0)
EOF
grep -qE "offloaded [1-9][0-9]*/" "$R"/server_M0.log 2>/dev/null && ok "llama-server do M0 com offload" || bad "llama-server do M0 sem offload para GPU"

printf '\n%d PASS, %d FAIL. Resumo do ensaio: %s/RESUMO.md\n' "$PASS" "$FAIL" "$R"
[[ $FAIL -eq 0 ]] && echo "Pronto para a campanha com o modelo real." || echo "Corrija os FAIL antes da campanha real."
exit $(( FAIL > 0 ))
