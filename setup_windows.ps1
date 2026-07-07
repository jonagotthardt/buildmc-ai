# setup_windows.ps1 — install BuildMC AI environment on Windows
# Run in PowerShell as normal user (not admin needed)

$ErrorActionPreference = "Stop"

$pythonDir = "D:\Python310"
$venvDir = "$env:USERPROFILE\BuildMCDev\buildmc-ai-py310"
$repoDir = "$env:USERPROFILE\CascadeProjects\buildmc-ai"

Write-Host "[setup_windows] Checking Python 3.10..."
if (-not (Test-Path "$pythonDir\python.exe")) {
    Write-Error "[setup_windows] Python 3.10 not found at $pythonDir. Please install it first."
    exit 1
}

Write-Host "[setup_windows] Creating virtual environment..."
& "$pythonDir\python.exe" -m venv $venvDir

Write-Host "[setup_windows] Installing PyTorch + DirectML..."
& "$venvDir\Scripts\python.exe" -m pip install --upgrade pip
& "$venvDir\Scripts\python.exe" -m pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cpu
& "$venvDir\Scripts\python.exe" -m pip install torch-directml

Write-Host "[setup_windows] Installing training dependencies..."
& "$venvDir\Scripts\python.exe" -m pip install transformers peft trl datasets accelerate

Write-Host "[setup_windows] Installing llama-cpp-python with Vulkan support..."
$env:CMAKE_ARGS = "-DGGML_VULKAN=ON"
& "$venvDir\Scripts\python.exe" -m pip install llama-cpp-python --no-cache-dir

Write-Host "[setup_windows] Installing BuildMC AI requirements..."
& "$venvDir\Scripts\python.exe" -m pip install -r "$repoDir\requirements.txt"

Write-Host "[setup_windows] Linking .venv to project..."
$linkDir = "$repoDir\.venv"
if (Test-Path $linkDir) {
    Remove-Item -Recurse -Force $linkDir -ErrorAction SilentlyContinue
    if (Test-Path $linkDir) {
        cmd /c rmdir /s /q $linkDir
    }
}
cmd /c mklink /J $linkDir $venvDir

Write-Host "[setup_windows] Verifying DirectML..."
& "$venvDir\Scripts\python.exe" -c "import torch; import torch_directml; print('PyTorch:', torch.__version__); print('DirectML devices:', torch_directml.device_count())"

Write-Host "[setup_windows] Done."
Write-Host "[setup_windows] Run 'run_api_server.bat' or 'train_windows.bat' to start."
