@echo off
rem CODE RED VORTEX, one command on Windows.
rem   codered            start the H2R API and open the CODE RED Studio desktop app
rem   codered check      check this machine for the Isaac Sim part
rem   codered isaac      Isaac Sim live demo (Linux only today; see README, "Platforms")
setlocal
set "ROOT=%~dp0"
set "cmd=%~1"
if "%cmd%"=="" set "cmd=studio"

if /i "%cmd%"=="studio" goto studio
if /i "%cmd%"=="check"  ( call "%ROOT%isaac\setup.bat" -Check & exit /b %ERRORLEVEL% )
if /i "%cmd%"=="isaac"  ( call "%ROOT%isaac\codered.bat" %2 & exit /b %ERRORLEVEL% )
echo usage: codered [studio^|check^|isaac] 1>&2
exit /b 2

:studio
where npm >nul 2>nul || call :install OpenJS.NodeJS.LTS "Node.js" || exit /b 1
where python >nul 2>nul || call :install Python.Python.3.12 "Python 3.12"
where powershell >nul 2>nul || ( echo PowerShell is required to start the H2R API. 1>&2 & exit /b 1 )
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%start-h2r.ps1"
exit /b %ERRORLEVEL%

:install
where winget >nul 2>nul || ( echo %~2 is missing and winget is not available. Install %~2 and run codered again. 1>&2 & exit /b 1 )
echo Installing %~2 with winget...
winget install -e --id %1 --accept-package-agreements --accept-source-agreements || exit /b 1
rem winget changes PATH for new terminals only; reload it here so this run can continue.
for /f "usebackq delims=" %%p in (`powershell -NoProfile -Command "[Environment]::GetEnvironmentVariable('Path','Machine')+';'+[Environment]::GetEnvironmentVariable('Path','User')"`) do set "PATH=%%p"
exit /b 0
