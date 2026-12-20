# One-command local launcher for SIGHTLINE (Backend + Frontend)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = "C:\Users\seeth\AppData\Local\Programs\Python\Python312\python.exe"
if (-not (Test-Path $Python)) {
  $Python = "python"
}

Write-Host "Starting SIGHTLINE FastAPI backend on http://127.0.0.1:8001 ..." -ForegroundColor Cyan
Start-Process -FilePath $Python -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8001", "--reload" -WorkingDirectory "$Root\backend"

Write-Host "Starting SIGHTLINE React + Vite frontend on http://localhost:5173 ..." -ForegroundColor Cyan
Start-Process -FilePath "npm.cmd" -ArgumentList "run", "dev" -WorkingDirectory "$Root\frontend"

Write-Host "Open http://localhost:5173 in your browser." -ForegroundColor Green
