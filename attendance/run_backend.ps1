# Chay backend (http://127.0.0.1:8000, tai lieu API: /docs)
Set-Location "$PSScriptRoot\backend"
& .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
