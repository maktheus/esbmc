# Preparação da campanha da Entrega IV na máquina Jabil (Windows, 1x RTX 2000 Ada 16 GB).
# Baixa o llama.cpp b12800 (CUDA 12.4) e os conjuntos de dados do kit, e registra o SHA-256 de tudo.
$ErrorActionPreference = "Stop"
$H = "$env:USERPROFILE\fws"
New-Item -ItemType Directory -Force "$H\llama", "$H\data", "$H\runs" | Out-Null
Set-Location $H
$rel = "https://github.com/ggml-org/llama.cpp/releases/download/b12800"
foreach ($z in "llama-b12800-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip") {
  if (-not (Test-Path "$H\$z")) { curl.exe -fsSL -o "$H\$z" "$rel/$z" }
  Expand-Archive -Force "$H\$z" "$H\llama"
}
$d = "$H\data"
if (-not (Test-Path "$d\wikitext-2-raw\wiki.test.raw")) {
  curl.exe -fsSL -o "$d\wikitext-2-raw-v1.zip" "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
  Expand-Archive -Force "$d\wikitext-2-raw-v1.zip" $d
}
if (-not (Test-Path "$d\hellaswag_val_full.txt")) { curl.exe -fsSL -o "$d\hellaswag_val_full.txt" "https://raw.githubusercontent.com/klosax/hellaswag_text_data/main/hellaswag_val_full.txt" }
if (-not (Test-Path "$d\winogrande-debiased-eval.csv")) { curl.exe -fsSL -o "$d\winogrande-debiased-eval.csv" "https://huggingface.co/datasets/ikawrakow/winogrande-eval-for-llama.cpp/raw/main/winogrande-debiased-eval.csv" }
if (-not (Test-Path "$d\mmlu-validation.bin")) { curl.exe -fsSL -o "$d\mmlu-validation.bin" "https://huggingface.co/datasets/ikawrakow/validation-datasets-for-llama.cpp/resolve/main/mmlu-validation.bin" }
Get-ChildItem "$H\*.zip", "$d\*" -File -Recurse | Get-FileHash -Algorithm SHA256 |
  ForEach-Object { "{0}  {1}" -f $_.Hash.ToLower(), $_.Path } | Set-Content -Encoding utf8 "$H\SHA256SUMS.txt"
& "$H\llama\llama-perplexity.exe" --version 2>&1 | Select-Object -First 3
Get-Content "$H\SHA256SUMS.txt"
