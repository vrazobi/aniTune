# Jalankan AniTune KGQA secara lokal.  Pakai:  powershell -ExecutionPolicy Bypass -File run_app.ps1
param([int]$Port = 8502)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot   # animav.py membaca berkas .ttl dengan path relatif

# 1. Pastikan server Ollama hidup dan model tersedia
try { Invoke-RestMethod http://localhost:11434/api/version -TimeoutSec 3 | Out-Null }
catch {
    Write-Host "Menyalakan Ollama..."
    Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 5
}
if (-not (ollama list | Select-String "qwen2.5:3b")) { ollama pull qwen2.5:3b }

# 2. Buat venv Python 3.13 bila belum ada
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    uv venv --python 3.13 .venv
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt
}

# 3. Jalankan Streamlit
.venv\Scripts\python.exe -m streamlit run animav.py --server.address localhost --server.port $Port --server.headless true --browser.gatherUsageStats false
