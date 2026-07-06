@echo off
title GPT-SoVITS v2Pro TTS
cd /d "%~dp0"

echo ===========================================
echo   GPT-SoVITS v2Pro TTS Server
echo ===========================================
echo.
echo   Loading model... (~20s)
echo   Browser will open when ready
echo.
echo   Config:
echo     config.json = prompt_text + voice
echo     voice/trim.py = trim audio clips
echo   Output: output/ folder
echo   Web UI: http://localhost:18765
echo ===========================================
echo.

start "" http://localhost:18765
.venv\Scripts\python.exe gsv_server.py
pause
