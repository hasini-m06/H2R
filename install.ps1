# CODE RED VORTEX installer for Windows. Paste in PowerShell:
#   irm https://raw.githubusercontent.com/tharunpista/code-red-vortex/main/install.ps1 | iex
# Installs git if missing, clones (or updates) the repo into the current folder, then runs codered.bat.
$ErrorActionPreference = 'Stop'
$repo = 'https://github.com/tharunpista/code-red-vortex.git'
$dir  = Join-Path (Get-Location) 'code-red-vortex'
$ref  = if ($env:CODERED_REF) { $env:CODERED_REF } else { 'v0.1.0' }   # a tagged release; set CODERED_REF=main for the latest code

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) { throw 'git is missing and winget is not available. Install git from https://git-scm.com and paste the command again.' }
    Write-Host 'Installing git with winget...'
    winget install -e --id Git.Git --accept-package-agreements --accept-source-agreements
    # winget changes PATH for new terminals only; reload it so this run can continue.
    $env:Path = [Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User')
}

if (Test-Path (Join-Path $dir '.git')) {
    Write-Host "Updating $dir to $ref"
    git -C $dir fetch -q --depth 1 origin $ref
    if ($LASTEXITCODE -eq 0) { git -C $dir checkout -q FETCH_HEAD }
} else {
    git clone -q --depth 1 --branch $ref $repo $dir
}
if ($LASTEXITCODE -ne 0) { throw 'Could not download the repository. Check your internet connection and try again.' }

& (Join-Path $dir 'codered.bat')
