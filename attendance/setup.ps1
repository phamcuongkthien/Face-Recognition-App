# Chay tu thu muc goc du an:  powershell -ExecutionPolicy Bypass -File .\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\backend"

if (-not (Test-Path ".venv")) { py -3.11 -m venv .venv }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -c "import fastapi, sqlalchemy, cv2, numpy, onnxruntime; print('OK numpy', numpy.__version__)"

if (-not (Test-Path ".env")) { Copy-Item ".env.example" ".env"; Write-Host "Da tao backend\.env" }

# Tai model nhan dien (can Internet, ~120MB)
& .\.venv\Scripts\python.exe scripts\download_models.py

# Tao du lieu mau (tai khoan, lop, sinh vien)
& .\.venv\Scripts\python.exe scripts\seed.py

# Cai frontend
Set-Location "$PSScriptRoot\frontend"
npm install

Write-Host "Xong! Chay he thong bang: run_backend.ps1 va run_frontend.ps1 (2 cua so PowerShell)" -ForegroundColor Green
