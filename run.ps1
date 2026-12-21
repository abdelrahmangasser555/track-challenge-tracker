# One-shot setup + Streamlit dashboard (Windows PowerShell)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$python = $null
foreach ($candidate in @("py", "python3", "python")) {
    if (Get-Command $candidate -ErrorAction SilentlyContinue) {
        $python = $candidate
        break
    }
}
if (-not $python) {
    Write-Host "Python 3.10+ not found. Install from https://www.python.org/downloads/ and ensure 'Add to PATH' is checked." -ForegroundColor Red
    exit 1
}

& $python run_dashboard.py @args