# install_buildmc_ai_windows.ps1
# One-click installer for BuildMC AI on Windows.
# Downloads Python 3.10, sets up the project + venv, installs the MSI, and creates a shortcut.
# Run in PowerShell as normal user (MSI install may prompt for admin).

$ErrorActionPreference = "Stop"

$pythonUrl = "https://www.python.org/ftp/python/3.10.11/python-3.10.11-amd64.exe"
$pythonDir = "D:\Python310"
$pythonInstaller = "$env:TEMP\python-3.10.11-amd64.exe"

$repoUrl = "https://github.com/jonagotthardt/buildmc-ai.git"
$repoDir = "$env:USERPROFILE\CascadeProjects\buildmc-ai"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$localSourceDir = if (Test-Path (Join-Path $scriptDir "buildmc_ai")) { $scriptDir } else { $null }

$msiName = "BuildMC AI_0.1.0_x64_en-US.msi"
$msiSource = Join-Path $scriptDir $msiName

function Write-Step {
    param([string]$msg)
    Write-Host "[install] $msg" -ForegroundColor Cyan
}

# 1. Install Python 3.10
Write-Step "Checking Python 3.10..."
if (-not (Test-Path "$pythonDir\python.exe")) {
    Write-Step "Downloading Python 3.10 installer..."
    Invoke-WebRequest -Uri $pythonUrl -OutFile $pythonInstaller -UseBasicParsing
    Write-Step "Installing Python 3.10 to $pythonDir..."
    & $pythonInstaller /quiet InstallAllUsers=0 PrependPath=1 TargetDir=$pythonDir
    if (-not (Test-Path "$pythonDir\python.exe")) {
        throw "Python installation failed."
    }
}

# 2. Clone or copy repository
Write-Step "Setting up project at $repoDir..."
if (Test-Path $repoDir) {
    Write-Step "Existing project found, keeping existing files."
} elseif ($localSourceDir) {
    Write-Step "Copying local project files to $repoDir..."
    New-Item -ItemType Directory -Force -Path $repoDir | Out-Null
    Copy-Item -Path "$localSourceDir\*" -Destination $repoDir -Recurse -Force -Exclude @("*.msi", "*.ps1", "target", "node_modules", "releases")
} else {
    Write-Step "Cloning repository from $repoUrl..."
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $repoDir) | Out-Null
    try {
        & git clone $repoUrl $repoDir 2>&1 | Out-Null
    } catch {
        throw "Git not available and no local source found. Cannot continue."
    }
}

# 3. Run project setup
Write-Step "Installing Python environment..."
$setupScript = Join-Path $repoDir "setup_windows.ps1"
if (Test-Path $setupScript) {
    & powershell -ExecutionPolicy Bypass -File $setupScript
} else {
    throw "setup_windows.ps1 not found in $repoDir"
}

# 4. Install MSI
Write-Step "Installing BuildMC AI desktop app..."
if (-not (Test-Path $msiSource)) {
    $msiSource = Join-Path $repoDir "desktop\src-tauri\target\release\bundle\msi" $msiName
}
if (-not (Test-Path $msiSource)) {
    throw "MSI installer not found: $msiSource"
}
& msiexec /i "$msiSource" /passive /norestart

# 5. Create desktop shortcut
Write-Step "Creating desktop shortcut..."
$shortcutPath = "$env:USERPROFILE\Desktop\BuildMC AI.lnk"
$targetPath = "$env:LOCALAPPDATA\BuildMC AI\BuildMC AI.exe"
$wsh = New-Object -ComObject WScript.Shell
$shortcut = $wsh.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $targetPath
$shortcut.WorkingDirectory = "$env:LOCALAPPDATA\BuildMC AI"
$shortcut.IconLocation = "$targetPath,0"
$shortcut.Save()

Write-Step "Installation complete."
Write-Step "Start BuildMC AI from the desktop shortcut."
