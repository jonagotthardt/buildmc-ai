# setup_zluda_windows.ps1 — install ZLUDA + Unsloth for AMD RX 6600 training on Windows
# Run as normal user after HIP SDK is installed as Admin.

$ErrorActionPreference = "Stop"

$pythonUrl = "https://www.python.org/ftp/python/3.10.11/python-3.10.11-amd64.exe"
$pythonDir = "D:\Python310"
$pythonInstaller = "$env:USERPROFILE\Python310\python-3.10.11-amd64.exe"
$venvDir = "$env:USERPROFILE\BuildMCDev\buildmc-ai-zluda"
$repoDir = "$env:USERPROFILE\CascadeProjects\buildmc-ai"
$zludaDir = "$env:USERPROFILE\ZLUDA"
$zludaLocalZip = "D:\ZLUDA-nightly-windows-rocm6-amd64.zip"
$zludaZip = "$env:USERPROFILE\ZLUDA-nightly-windows-rocm6-amd64.zip"
$zludaUrl = "https://github.com/lshqqytiger/ZLUDA/releases/download/rel.5e717459179dc272b7d7d23391f0fad66c7459cf/ZLUDA-nightly-windows-rocm6-amd64.zip"

Write-Host "[zluda] Checking Python 3.10..."
if (-not (Test-Path "$pythonDir\python.exe")) {
    New-Item -ItemType Directory -Force -Path $pythonDir | Out-Null
    Write-Host "[zluda] Downloading Python 3.10..."
    Invoke-WebRequest -Uri $pythonUrl -OutFile $pythonInstaller
    Write-Host "[zluda] Installing Python 3.10..."
    & $pythonInstaller /quiet InstallAllUsers=0 PrependPath=1 TargetDir=$pythonDir
}

Write-Host "[zluda] Creating ZLUDA virtual environment..."
if (Test-Path $venvDir) {
    Remove-Item -Recurse -Force $venvDir
}
& "$pythonDir\python.exe" -m venv $venvDir

Write-Host "[zluda] Installing PyTorch CUDA + Unsloth..."
& "$venvDir\Scripts\python.exe" -m pip install --upgrade pip
# PyTorch CUDA 12.1 wheels (ZLUDA pretends to be CUDA)
& "$venvDir\Scripts\python.exe" -m pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
& "$venvDir\Scripts\python.exe" -m pip install transformers peft trl datasets accelerate
& "$venvDir\Scripts\python.exe" -m pip install "unsloth[cu123] @ git+https://github.com/unslothai/unsloth.git"
& "$venvDir\Scripts\python.exe" -m pip install -r "$repoDir\requirements.txt"

Write-Host "[zluda] Preparing ZLUDA..."
if (Test-Path $zludaLocalZip) {
    Write-Host "[zluda] Using local ZLUDA archive from D:\"
    $zludaZip = $zludaLocalZip
} elseif (-not (Test-Path $zludaZip)) {
    Write-Host "[zluda] Downloading ZLUDA from GitHub..."
    Invoke-WebRequest -Uri $zludaUrl -OutFile $zludaZip
}
if (Test-Path $zludaDir) {
    Remove-Item -Recurse -Force $zludaDir
}
New-Item -ItemType Directory -Force -Path $zludaDir | Out-Null
Expand-Archive -Path $zludaZip -DestinationPath $zludaDir -Force

Write-Host "[zluda] Patching venv to use ZLUDA..."
$zludaFiles = Get-ChildItem -Path $zludaDir -Recurse -Filter "nvcuda.dll"
if ($zludaFiles.Count -eq 0) {
    Write-Error "nvcuda.dll not found in ZLUDA archive"
}
$zludaDll = $zludaFiles[0].FullName
$pythonDir = "$venvDir\Scripts"
Copy-Item -Path $zludaDll -Destination $pythonDir -Force
$sitePackages = Get-ChildItem -Path "$venvDir\Lib" -Filter "site-packages" -Directory | Select-Object -First 1
if ($sitePackages) {
    Copy-Item -Path $zludaDll -Destination $sitePackages.FullName -Force
}

Write-Host "[zluda] Linking ZLUDA venv to project..."
$linkDir = "$repoDir\.venv"
if (Test-Path $linkDir) {
    Remove-Item -Recurse -Force $linkDir -ErrorAction SilentlyContinue
    if (Test-Path $linkDir) {
        cmd /c rmdir /s /q $linkDir
    }
}
cmd /c mklink /J $linkDir $venvDir

Write-Host "[zluda] Verifying ZLUDA..."
& "$venvDir\Scripts\python.exe" -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('Device count:', torch.cuda.device_count())"

Write-Host "[zluda] Done."
Write-Host "[zluda] Run 'train_zluda_windows.bat' to start training."
