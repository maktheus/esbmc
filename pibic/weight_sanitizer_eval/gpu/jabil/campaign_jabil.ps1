# Campanha da Entrega IV na máquina Jabil (1x RTX 2000 Ada 16 GB; o GGUF de 17,7 GB não cabe inteiro,
# então parte das camadas fica na CPU: -ngl $NGL).
# Para cada variante de pesos: PPL + KL contra M0 (WikiText-2), HellaSwag, Winogrande e MMLU.
# Nenhum número é digitado: tudo sai dos logs em runs\<RUN>\.
param([int]$NGL = 52, [int]$CHUNKS = 40, [int]$TASKS = 400, [string]$VARIANTS = "M0,M1,M4,M5,M8")
$ErrorActionPreference = "Continue"
$H = "$env:USERPROFILE\fws"; $L = "$H\llama"; $D = "$H\data"
$RUN = Get-Date -Format "yyyyMMdd-HHmmss"; $O = "$H\runs\$RUN"; New-Item -ItemType Directory -Force $O | Out-Null
$man = Get-Content "$H\variants\manifest.json" -Raw | ConvertFrom-Json
# libera a GPU: descarrega o modelo do Ollama (volta no fim)
curl.exe -s http://localhost:11434/api/generate -d '{\"model\":\"qwen3.8:27b\",\"keep_alive\":0}' | Out-Null
Start-Sleep 5
nvidia-smi --query-gpu=memory.used --format=csv | Out-File "$O\gpu_before.txt"
$common = @("-ngl", "$NGL", "-c", "512", "-b", "512", "-t", "14", "--seed", "0")
$base = $man.variants.M0.gguf
foreach ($v in $VARIANTS.Split(",")) {
  $m = $man.variants.$v.gguf
  "== $v  $m" | Tee-Object -Append "$O\progress.txt"
  if ($v -eq "M0") {
    & "$L\llama-perplexity.exe" -m $m -f "$D\wikitext-2-raw\wiki.test.raw" --chunks $CHUNKS --kl-divergence-base "$O\M0.kld" @common *> "$O\$v.ppl.log"
  } else {
    & "$L\llama-perplexity.exe" -m $m --kl-divergence --kl-divergence-base "$O\M0.kld" @common *> "$O\$v.ppl.log"
  }
  & "$L\llama-perplexity.exe" -m $m -f "$D\hellaswag_val_full.txt" --hellaswag --hellaswag-tasks $TASKS @common *> "$O\$v.hellaswag.log"
  & "$L\llama-perplexity.exe" -m $m -f "$D\winogrande-debiased-eval.csv" --winogrande --winogrande-tasks $TASKS @common *> "$O\$v.winogrande.log"
  & "$L\llama-perplexity.exe" -m $m -bf "$D\mmlu-validation.bin" --multiple-choice --multiple-choice-tasks $TASKS @common *> "$O\$v.mmlu.log"
  "   feito $v $(Get-Date -Format HH:mm:ss)" | Tee-Object -Append "$O\progress.txt"
}
# devolve o modelo ao Ollama (mantido carregado, como estava)
curl.exe -s http://localhost:11434/api/generate -d '{\"model\":\"qwen3.8:27b\",\"keep_alive\":-1}' | Out-Null
"FIM $RUN" | Tee-Object -Append "$O\progress.txt"
