# One-step setup for Windows.
#
# Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File setup.ps1
#
# Creates a .venv virtual environment, installs requirements.txt, checks that
# the Connect Four environment loads, and runs the tests. Safe to run again.

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Write-Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Stop-Setup($msg) { Write-Host "`nSetup failed: $msg" -ForegroundColor Red; exit 1 }

# 1. Find Python 3.10+
Write-Step "Looking for Python 3.10 or newer"
$versionCheck = "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
$python = $null
foreach ($candidate in @(@("py", "-3"), @("python"), @("python3"))) {
    $exe = $candidate[0]
    $pyArgs = @($candidate | Select-Object -Skip 1)
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
    try { & $exe @pyArgs -c $versionCheck 2>$null } catch { continue }
    if ($LASTEXITCODE -eq 0) { $python = $candidate; break }
}
if (-not $python) {
    Stop-Setup "Python 3.10+ not found. Install it from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), then open a new terminal and run this again."
}
$pyExe = $python[0]
$pyArgs = @($python | Select-Object -Skip 1)
& $pyExe @pyArgs --version

# 2. Create the virtual environment
$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (Test-Path $venvPython) {
    Write-Step "Using existing .venv"
} else {
    Write-Step "Creating virtual environment in .venv"
    & $pyExe @pyArgs -m venv .venv
    if ($LASTEXITCODE -ne 0) { Stop-Setup "could not create .venv" }
}

# 3. Install dependencies
Write-Step "Installing dependencies (this can take a few minutes the first time)"
& $venvPython -m pip install --upgrade pip --quiet
& $venvPython -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Stop-Setup "pip install failed; see the error above" }

# 4. Check the Connect Four environment
Write-Step "Checking that PettingZoo Connect Four loads"
& $venvPython -c "from pettingzoo.classic import connect_four_v3; env = connect_four_v3.env(); env.reset(); print('Connect Four environment OK')"
if ($LASTEXITCODE -ne 0) { Stop-Setup "Connect Four environment failed to load" }

# 5. Run the tests
Write-Step "Running tests"
& $venvPython -m pytest -q
if ($LASTEXITCODE -ne 0) { Stop-Setup "some tests failed; see the output above" }

Write-Host "`nSetup complete." -ForegroundColor Green
Write-Host "Activate the environment in each new terminal with:"
Write-Host "  .venv\Scripts\Activate.ps1"
Write-Host "If PowerShell blocks that, run once:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned"
