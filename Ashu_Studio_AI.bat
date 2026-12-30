@echo off
setlocal
title Ashu Studio AI - Auto Shorts Director
cd /d "%~dp0"

echo ========================================================
echo    Ashu Studio AI  -  Auto YouTube Shorts Director
echo    100%% Local  ^|  Anime + Gaming  ^|  Zero Cloud Cost
echo ========================================================
echo.

set "PYCMD=python"
python --version >nul 2>&1
if errorlevel 1 (
  set "PYCMD=py -3"
  py -3 --version >nul 2>&1
  if errorlevel 1 goto :err_python
)

ffmpeg -version >nul 2>&1
if errorlevel 1 goto :err_ffmpeg

%PYCMD% -c "import fastapi, uvicorn, cv2, scipy, httpx, PIL, multipart, librosa, scenedetect, faster_whisper, onnxruntime, soundfile, yt_dlp, edge_tts" >nul 2>&1
if errorlevel 1 (
  echo [1/2] Installing Python dependencies ^(first-time setup^)...
  %PYCMD% -m pip install -r requirements.txt
  if errorlevel 1 goto :err_pip
)

if not exist "models\anime_head_latest_s.onnx" goto :setup_assets
if not exist "storage\sfx\drop_boom.wav" goto :setup_assets
goto :launch_app

:setup_assets
echo [2/2] Downloading local ONNX models, fonts and generating SFX...
%PYCMD% scripts\setup_models.py
if errorlevel 1 (
  echo [WARN] Some models could not download. App will still start with available models.
)

:launch_app
echo.
echo Starting Ashu Studio AI at http://127.0.0.1:8000 ...
echo Browser will open automatically. Keep this window open while editing.
echo.
%PYCMD% app.py
echo.
echo Server stopped.
pause
exit /b 0

:err_python
echo [ERROR] Python 3.10+ not found in PATH.
echo Install from https://www.python.org/downloads/ and check "Add Python to PATH".
pause
exit /b 1

:err_ffmpeg
echo [ERROR] FFmpeg not found in PATH.
echo Install on Windows with:  winget install Gyan.FFmpeg
echo Restart your terminal/PC and double-click Ashu_Studio_AI.bat again.
pause
exit /b 1

:err_pip
echo [ERROR] Failed to install dependencies from requirements.txt.
pause
exit /b 1
