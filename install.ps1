param(
    [string]$Model = "qwen2.5-coder:3b",
    [string]$InstallDir = "$env:USERPROFILE\.blackhole"
)

$ErrorActionPreference = "Stop"
Write-Host "=== Instalando BlackHole (Alexandria CLI) ===" -ForegroundColor Magenta

# 1. Verificar Python (py)
if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    Write-Host "[1/5] Instalando Python 3.13 via winget..." -ForegroundColor Yellow
    winget install -e --id Python.Python.3.13 --accept-package-agreements --accept-source-agreements
} else {
    Write-Host "[1/5] Python detectado." -ForegroundColor Green
}

# 2. Verificar Git
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "[2/5] Instalando Git via winget..." -ForegroundColor Yellow
    winget install -e --id Git.Git --accept-package-agreements --accept-source-agreements
} else {
    Write-Host "[2/5] Git detectado." -ForegroundColor Green
}

# 3. Verificar Ollama
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host "[3/5] Instalando Ollama via winget..." -ForegroundColor Yellow
    winget install -e --id Ollama.Ollama --accept-package-agreements --accept-source-agreements
} else {
    Write-Host "[3/5] Ollama detectado." -ForegroundColor Green
}

# 4. Clonar o actualizar repositorio
Write-Host "[4/5] Descargando BlackHole en $InstallDir..." -ForegroundColor Cyan
if (Test-Path "$InstallDir\.git") {
    git -C $InstallDir pull
} else {
    if (Test-Path $InstallDir) { Remove-Item $InstallDir -Recurse -Force }
    git clone https://github.com $InstallDir
}

py -m pip install --upgrade pip
py -m pip install -r "$InstallDir\requirements.txt"

# 5. Descargar modelo en Ollama y registrar comandos bh / blackhole
Write-Host "[5/5] Descargando modelo $Model en Ollama y configurando comandos 'bh' y 'blackhole'..." -ForegroundColor Cyan
Start-Process "ollama" -ArgumentList "serve" -WindowStyle Hidden -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2
ollama pull $Model

$binDir = "$env:USERPROFILE\bin"
New-Item -ItemType Directory -Path $binDir -Force | Out-Null

$bhCmd = "@echo off`r`npy `"$InstallDir\main.py`" %*`r`n"
[System.IO.File]::WriteAllText("$binDir\blackhole.cmd", $bhCmd)
[System.IO.File]::WriteAllText("$binDir\bh.cmd", $bhCmd)

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($userPath -notlike "*$binDir*") {
    [Environment]::SetEnvironmentVariable("Path", "$userPath;$binDir", "User")
}
$env:Path += ";$binDir"

Write-Host "`nListo! Abre una terminal nueva en cualquier carpeta y escribe: bh" -ForegroundColor Green