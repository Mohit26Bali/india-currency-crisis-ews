@echo off
rem Starts the dashboard with whichever Python is on PATH (a virtual environment, conda or the py launcher).
setlocal
cd /d "%~dp0"

set "PY="
where python >nul 2>nul && set "PY=python"
if not defined PY ( where py >nul 2>nul && set "PY=py -3" )
if not defined PY (
    echo Python was not found. Install Python 3.10 or newer, then run: pip install -r requirements.txt
    pause
    exit /b 1
)

echo Starting India EWS Dashboard...
echo Open your browser at: http://127.0.0.1:8050
echo Press Ctrl+C to stop.
echo.
%PY% dashboard\app.py
pause
