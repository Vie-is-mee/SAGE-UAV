# Mở demo SAGE-UAV (Streamlit) trên máy này.
# Dùng:  powershell -ExecutionPolicy Bypass -File demo\run_streamlit_demo.ps1 [-Python <đường dẫn python của venv demo>]
param([string]$Python = 'I:\PythonEnvs\cs331-demo\Scripts\python.exe')
$ErrorActionPreference = 'Stop'
# PYTHONPATH toàn cục có thể kéo numpy 2.x vào venv và làm hỏng torch 2.1, nên xóa trong phiên này.
$env:PYTHONPATH = ''
$env:PYTHONIOENCODING = 'utf-8'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
& $Python -m streamlit run demo\streamlit_app.py --server.headless false --browser.gatherUsageStats false -- --artefacts demo\artefacts.json
