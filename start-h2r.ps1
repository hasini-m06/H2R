$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$studio = Join-Path $root 'studio'
$ownedBackend = $null
$logRoot = Join-Path $root '.h2r\logs'
New-Item -ItemType Directory -Path $logRoot -Force | Out-Null

function Test-H2rApi {
    try {
        $null = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/status' -TimeoutSec 1
        return $true
    } catch { return $false }
}

try {
    if (-not (Test-H2rApi)) {
        $venvPython = Join-Path $root '.venv\Scripts\python.exe'
        if (Test-Path -LiteralPath $venvPython) {
            $python = $venvPython
        } else {
            $pythonCommand = Get-Command python.exe -ErrorAction SilentlyContinue
            if (-not $pythonCommand) { throw 'Python 3.11 or 3.12 is required. Install the H2R Python dependencies first.' }
            $python = $pythonCommand.Source
        }
        & $python -c 'import fastapi, uvicorn, cv2, numpy' 2>$null
        if ($LASTEXITCODE -ne 0) { throw 'H2R Python dependencies are missing. Run: python -m pip install -e ".[test]"' }
        $env:PYTHONPATH = Join-Path $root 'backend'
        $ownedBackend = Start-Process -FilePath $python `
            -ArgumentList @('-m','uvicorn','h2r.api.app:app','--host','0.0.0.0','--port','8000') `
            -WorkingDirectory $root -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput (Join-Path $logRoot 'api.stdout.log') `
            -RedirectStandardError (Join-Path $logRoot 'api.stderr.log')
        $ready = $false
        for ($attempt = 0; $attempt -lt 40; $attempt++) {
            if ($ownedBackend.HasExited) { throw "H2R API exited during startup. See $logRoot" }
            if (Test-H2rApi) { $ready = $true; break }
            Start-Sleep -Milliseconds 250
        }
        if (-not $ready) { throw "H2R API did not become ready on port 8000. See $logRoot" }
    }

    $npmCommand = Get-Command npm.cmd -ErrorAction SilentlyContinue
    if (-not $npmCommand) { throw 'Node.js 20+ and npm are required to run the CODE RED Studio.' }
    $studioLauncher = Join-Path $studio 'Start-CodeRed.bat'
    & $env:ComSpec /d /c "call `"$studioLauncher`""
    if ($LASTEXITCODE -ne 0) { throw 'CODE RED Studio exited with an error.' }
} finally {
    if ($ownedBackend -and -not $ownedBackend.HasExited) {
        Stop-Process -Id $ownedBackend.Id -Force -ErrorAction SilentlyContinue
    }
}
