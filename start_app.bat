@echo off
title Heartbeat Classification
cd /d "%~dp0"

set "URL=http://localhost:8501"
set "HEALTH=http://127.0.0.1:8501/_stcore/health"
set "PY=D:\hb\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" goto nopython
if not exist "data\processed\beats.npz" goto nodata

curl -s -o nul %HEALTH%
if not errorlevel 1 goto running

echo Starting the app. The browser opens by itself when it is ready.
echo Keep this window open during the demo. Close it to stop the app.
echo.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 120; $i++) { try { Invoke-WebRequest -UseBasicParsing '%HEALTH%' -TimeoutSec 2 | Out-Null; Start-Process '%URL%'; break } catch { Start-Sleep -Seconds 1 } }"
set TF_CPP_MIN_LOG_LEVEL=3
"%PY%" -m streamlit run app\app.py --server.headless true --server.address 127.0.0.1 --server.port 8501
echo.
echo The app has stopped.
pause
exit /b

:running
echo The app is already running. Opening the browser.
start "" %URL%
exit /b

:nopython
echo Python environment not found in D:\hb or .venv.
echo Create it with the commands in README.md, then try again.
pause
exit /b 1

:nodata
echo The heartbeat data is missing: data\processed\beats.npz
echo Copy that file from another laptop, or run these two commands here:
echo   "%PY%" -m src.download
echo   "%PY%" -m src.preprocess
pause
exit /b 1
