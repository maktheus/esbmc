# Respostas reais nos 4 prompts da Entrega IV, pelo llama-server com o template Jinja do próprio GGUF.
# M0: original. M6: PATCH-04 (template com default('none')). M7: original com enable_thinking=false.
# M1, M4, M5, M8: variantes de pesos. Registra resposta bruta, raciocínio, tokens e latência (fws.prompts).
param([int]$NGL = 52, [string]$RUN = "", [string]$ONLY = "")
$ErrorActionPreference = "Continue"
$H = "$env:USERPROFILE\fws"; $K = "$H\kit"; $PY = "C:\Users\msuchoa_local\AppData\Local\Microsoft\WindowsApps\python.exe"   # o venv aponta para o Python do Administrador, ilegível na tarefa agendada
if (-not $RUN) { $RUN = (Get-ChildItem "$H\runs" | Sort-Object Name | Select-Object -Last 1).Name }
$O = "$H\runs\$RUN\prompts"; New-Item -ItemType Directory -Force $O | Out-Null
$man = Get-Content "$H\variants\manifest.json" -Raw | ConvertFrom-Json
curl.exe -s http://localhost:11434/api/generate -d '{\"model\":\"qwen3.8:27b\",\"keep_alive\":0}' | Out-Null
Start-Sleep 5
$jobs = @(
  @{v="M0"; g=$man.variants.M0.gguf; tpl=""; kw=""; b="64,512"},
  # PowerShell 5 remove aspas internas ao chamar executáveis nativos: as aspas do JSON precisam de \"
  @{v="M7"; g=$man.variants.M0.gguf; tpl=""; kw='{\"enable_thinking\": false}'; b="64,512"},
  @{v="M6"; g=$man.variants.M0.gguf; tpl="$K\config\template_patch04.jinja"; kw=""; b="64,512"},
  @{v="M1"; g=$man.variants.M1.gguf; tpl=""; kw=""; b="512"},
  @{v="M4"; g=$man.variants.M4.gguf; tpl=""; kw=""; b="512"},
  @{v="M5"; g=$man.variants.M5.gguf; tpl=""; kw=""; b="512"},
  @{v="M8"; g=$man.variants.M8.gguf; tpl=""; kw=""; b="512"}
)
foreach ($j in $jobs) {
  if ($ONLY -and ($ONLY.Split(",") -notcontains $j.v)) { continue }
  $a =@("-m", $j.g, "-ngl", "$NGL", "-c", "4096", "--jinja", "--port", "8080", "--seed", "0")
  if ($j.tpl) { $a += @("--chat-template-file", $j.tpl) }
  $srv = Start-Process -FilePath "$H\llama\llama-server.exe" -ArgumentList $a -PassThru -NoNewWindow `
         -RedirectStandardOutput "$O\$($j.v).server.out.log" -RedirectStandardError "$O\$($j.v).server.err.log"
  for ($i = 0; $i -lt 180; $i++) { Start-Sleep 2; try { if ((Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8080/health).StatusCode -eq 200) { break } } catch {} }
  $pa = @("-m", "fws.prompts", "--variant", $j.v, "--backend", "openai", "--url", "http://127.0.0.1:8080",
          "--suite", "$K\prompts\suite.jsonl", "--budgets", $j.b, "--out", "$O\responses.jsonl")
  if ($j.kw) { $pa += @("--template-kwargs", $j.kw) }
  Push-Location $K; & $PY @pa *>> "$O\prompts.log"; Pop-Location
  Stop-Process -Id $srv.Id -Force; Start-Sleep 5
  "feito $($j.v) $(Get-Date -Format HH:mm:ss)" | Tee-Object -Append "$O\progress.txt"
}
curl.exe -s http://localhost:11434/api/generate -d '{\"model\":\"qwen3.8:27b\",\"keep_alive\":-1}' | Out-Null
"FIM" | Tee-Object -Append "$O\progress.txt"
