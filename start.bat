@echo off
cd /d "%~dp0"
if exist "%~dp0.venv\Scripts\python.exe" (
    set "PY=%~dp0.venv\Scripts\python.exe"
) else if exist "%~dp0venv\Scripts\python.exe" (
    set "PY=%~dp0venv\Scripts\python.exe"
) else (
    set "PY=python"
)

echo Cleaning up any previous Python processes...
taskkill /F /IM python.exe >nul 2>&1
timeout /t 1 /nobreak >nul

echo Starting DissTraqt Flask Server...
start "DissTraqt Server" cmd /k ""%PY%" app.py"

timeout /t 3 /nobreak >nul

echo Starting DissTraqt GPU Detector...
start "DissTraqt Detector" cmd /k ""%PY%" -u detector_web.py"

timeout /t 2 /nobreak >nul
start http://localhost:5000

echo DissTraqt launched. Close the two windows or run stop.bat to shut down.
