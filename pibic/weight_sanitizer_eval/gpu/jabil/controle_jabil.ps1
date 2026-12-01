# Etapa final na Jabil: (1) M7 (enable_thinking=false) nos 4 prompts; (2) controle de determinismo
# M0 contra M0 (KL e "mesmo top-1" de duas execuções do mesmo arquivo), que calibra o ruído das
# medidas de KL das variantes.
param([string]$RUN = "20261130-185909", [int]$NGL = 52, [int]$CHUNKS = 40)
$H = "$env:USERPROFILE\fws"; $O = "$H\runs\$RUN"
& powershell -ExecutionPolicy Bypass -File "$H\kit\prompts_jabil_v2.ps1" -RUN $RUN -ONLY M7
curl.exe -s http://localhost:11434/api/generate -d '{\"model\":\"qwen3.8:27b\",\"keep_alive\":0}' | Out-Null
Start-Sleep 5
& "$H\llama\llama-perplexity.exe" -m "$H\variants\M0.gguf" --kl-divergence --kl-divergence-base "$O\M0.kld" `
  -ngl $NGL -c 512 -b 512 -t 14 --seed 0 *> "$O\M0rep.ppl.log"
curl.exe -s http://localhost:11434/api/generate -d '{\"model\":\"qwen3.8:27b\",\"keep_alive\":-1}' | Out-Null
"FIM controle" | Out-File -Append "$O\controle.txt"
