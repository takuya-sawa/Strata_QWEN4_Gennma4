@echo off
rem Qwen4-35B-A3B (Unsloth UD-Q4_K_M) with pictures: starts the Strata API server for this fork.
rem Run it from here (double-click START-QWEN4.bat). Needs models\qwen4-q4km-run.json (docs\QWEN4_RTX50.md, step 4).
rem   START-QWEN4.bat            listen on this PC and the LAN (0.0.0.0), no API key
rem   START-QWEN4.bat local      this PC only (127.0.0.1)
rem The first start takes one to three minutes while the experts load; the PC can be slow for that time.
setlocal
set "PYTHONUTF8=1"
title Strata Qwen4
cd /d "%~dp0terminal"

set "CFG=%~dp0models\qwen4-q4km-run.json"
set "HOSTADDR=0.0.0.0"
if /i "%~1"=="local" set "HOSTADDR=127.0.0.1"
if not exist "%CFG%" (
  echo Missing %CFG%
  echo Make it as docs\QWEN4_RTX50.md, step 4 says, then run this again.
  pause
  exit /b 1
)

rem the Python of the installed Strata Control (it carries the packages the server needs), else the repository's .venv, else python on PATH
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=%~dp0terminal\.venv\Scripts\python.exe"
if exist "%LOCALAPPDATA%\Programs\Strata\control\python\python.exe" set "PY=%LOCALAPPDATA%\Programs\Strata\control\python\python.exe"

echo.
echo  Qwen4-35B-A3B  http://%HOSTADDR%:18600/v1   (context 32K, pictures on)
if "%HOSTADDR%"=="0.0.0.0" echo  Reachable from the LAN with NO API key: use it on a network you trust.
echo  Close this window to stop the model.
echo.
"%PY%" strata.py serve --profile "%CFG%" --host %HOSTADDR% --port 18600
echo.
echo  The server stopped.
pause
